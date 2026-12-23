"""Train/val-only diagnostics for per-period exponential scores and easy-chart trimming."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_mid_bursts as b  # noqa: E402

OUT = b.OUT.with_name("exp_filter.json")


def period_scores(rows, base=np.e):
    seg, ids = pd.factorize(rows.player_id)
    n = np.bincount(seg)
    plays = np.bincount(seg, weights=rows.n_plays)
    d = rows.score.to_numpy()
    loss = rows.loss.to_numpy(float)
    high = loss < b.f.bounds.CAP
    total = np.zeros(len(n))
    incident = np.zeros(len(rows))
    groups = [idx for idx in rows.groupby("player_id", sort=False).indices.values() if len(idx) > 1]
    for i, j in b.f.bounds.pair_blocks(groups):
        gap = d[i] - d[j]
        rev = (gap * (loss[i] - loss[j]) < 0) & ~(high[i] & high[j])
        u, v = i[rev], j[rev]
        weight = np.power(base, np.abs(gap[rev]))
        np.add.at(total, seg[u], weight)
        np.add.at(incident, u, weight)
        np.add.at(incident, v, weight)
    np.testing.assert_allclose(np.bincount(seg, weights=incident), 2 * total, rtol=1e-10)
    peak = np.zeros_like(total)
    np.maximum.at(peak, seg, incident)
    return seg, ids, n, plays, total, incident, peak


def loo(rows, z, seg, plays, total, incident, base=np.e):
    """Remove BOTH records, their plays, and every edge incident to either."""
    e, h = z.easy.to_numpy(), z.hard.to_numpy()
    s = seg[e]
    p = rows.n_plays.to_numpy()
    mass = total[s] - incident[e] - incident[h] + np.where(z.rev.to_numpy() == 1, np.power(base, z.gap), 0)
    den = plays[s] - p[e] - p[h]
    assert (mass >= -1e-9 * np.maximum(total[s], 1)).all()
    return np.maximum(mass, 0) / np.maximum(den, 1)


def trim_order(rows):
    return (
        rows.sort_values(["player_id", "score", "beatmap_id"])
        .groupby("player_id")
        .cumcount()
        .reindex(rows.index)
        .to_numpy()
    )


def inventory(rows, seg, keep):
    ell = rows.loss.to_numpy(float)

    def count(mask):
        return np.bincount(seg[mask], minlength=seg.max() + 1)

    n = count(keep)
    h = count(keep & (ell < b.f.bounds.CAP))
    passed = count(keep & (ell <= np.log1p(-0.965)))
    pairs = (n * (n - 1) - h * (h - 1)) // 2
    w = 2 / np.maximum(n - 1, 1)
    dan = passed * (n - passed)
    return dict(
        periods=int((pairs > 0).sum()),
        records=int(n.sum()),
        pairs=int(pairs.sum()),
        mass=float((pairs * w).sum()),
        dan=int(dan.sum()),
        dan_mass=float((dan * w).sum()),
    ), w


def tail_stats(z, seg, keep, w, acc):
    e, h = z.easy.to_numpy(), z.hard.to_numpy()
    ok = keep[e] & keep[h]
    rev = z.rev.to_numpy() == 1
    strong = (acc[h] - acc[e]) >= 1
    mass = w[seg[e]]
    return dict(
        pairs=int(ok.sum()),
        r=int((ok & rev).sum()),
        forward=int((ok & (z.rev.to_numpy() == 0)).sum()),
        strong=int((ok & strong).sum()),
        mass=float(mass[ok].sum()),
        wr=float(mass[ok & rev].sum()),
        rate=float(mass[ok & rev].sum() / mass[ok].sum()) if ok.any() else None,
    )


def audit_loo(z, scores, cut, seg):
    flag = scores > cut
    rev = z.rev.to_numpy() == 1
    w = z.w.to_numpy()
    return dict(
        flagged=int(flag.sum()),
        r=int((flag & rev).sum()),
        periods=int(np.unique(seg[z.easy.to_numpy()[flag]]).size),
        weighted_rate=float(w[flag & rev].sum() / w[flag].sum()) if flag.any() else None,
        rest_rate=float(w[~flag & rev].sum() / w[~flag].sum()) if (~flag).any() else None,
    )


def targeted(rows, seg, plays, total, incident, peak, cut):
    """Remove one dominant record if that alone suffices, otherwise drop the period."""
    drop = total > cut * plays
    primary = (incident == peak[seg]) & drop[seg] & (incident >= 0.9 * total[seg])
    # For a single reversal the endpoints may tie. Prefer the easier chart.
    top = rows[primary].sort_values(["score", "beatmap_id"]).drop_duplicates("player_id").index.to_numpy()
    s = seg[top]
    denom = plays[s] - rows.n_plays.to_numpy()[top]
    picked = top[(total[s] - incident[top]) <= cut * denom]
    drop[seg[picked]] = False
    keep = ~drop[seg]
    keep[picked] = False
    return keep, len(picked)


def analyze(part, reference=None):
    rows, mid, _, digests, far, flagged = b.load(part)
    seg, ids, n, plays, total, incident, peak = period_scores(rows)
    score = total / plays
    order = trim_order(rows)
    tails = dict(mid=mid, far=far)
    acc = -100 * np.expm1(rows.loss.to_numpy(float))
    first = ~rows.player_id.duplicated().to_numpy()
    report = dict(ha50=digests, arms={}, chart_cuts={}, five_cuts={})

    def evaluate(name, keep):
        info, w = inventory(rows, seg, keep)
        for key, z in tails.items():
            info[key] = tail_stats(z, seg, keep, w, acc)
        report["arms"][name] = info
        return info

    base = evaluate("all", np.ones(len(rows), bool))
    assert base["pairs"] == dict(train=7608061, val=183488)[part]
    evaluate("a995_far", ~np.isin(ids, flagged)[seg])
    for q in [1, 2, 5, 10, 15, 20]:
        evaluate(f"easy{q}", order >= (q * n[seg]) // 100)
    held = {k: loo(rows, z, seg, plays, total, incident) for k, z in tails.items()}
    for cut in [1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500]:
        drop = score > cut
        info = evaluate(f"exp{cut}", ~drop[seg])
        info.update(
            dropped=int(drop.sum()),
            first=int(((rows.player_seg.to_numpy()[first] == 0) & drop).sum()),
            single_record=int((drop & (peak >= total - 1e-7)).sum()),
            dominated=int((drop & (peak >= 0.9 * total)).sum()),
            loo={k: audit_loo(z, held[k], cut, seg) for k, z in tails.items()},
        )
        if cut in (20, 30, 50, 100):
            alt = total / n
            limit = (
                float(np.sort(alt)[-int(drop.sum()) - 1])
                if reference is None
                else reference["chart_cuts"][cut]
            )
            report["chart_cuts"][cut] = limit
            other = evaluate(f"by_chart{cut}", ~(alt > limit)[seg])
            other["overlap"] = int(((alt > limit) & drop).sum())
            keep, saved = targeted(rows, seg, plays, total, incident, peak, cut)
            one = evaluate(f"one{cut}", keep)
            one["singles"] = saved
            one["lowest"] = int(
                ((order == 0) & (~keep) & (np.bincount(seg[keep], minlength=len(n))[seg] > 0)).sum()
            )
            for q in (5, 10):
                evaluate(f"local{cut}_{q}", ~drop[seg] | (order >= np.maximum(1, q * n[seg] // 100)))
    _, _, _, _, five, inc5, peak5 = period_scores(rows, 5.0)
    s5 = five / plays
    reverse = far[far.rev == 1]
    ix = seg[reverse.easy.to_numpy()]
    any_far = np.bincount(ix, minlength=len(n)) > 0
    evaluate("any_far", ~any_far[seg])
    for t in (200, 300, 350, 500, 1000):
        evaluate(f"union{t}", ~(any_far | (s5 > t))[seg])
    worst = ix[np.argmin(s5[ix])]
    report["min_far"] = dict(
        score=float(s5[worst]),
        plays=int(plays[worst]),
        charts=int(n[worst]),
        gaps=reverse.gap.to_numpy()[ix == worst].tolist(),
    )
    cuts = {
        str(t): t
        for t in (
            10,
            20,
            30,
            50,
            75,
            100,
            120,
            150,
            200,
            300,
            350,
            400,
            500,
            750,
            1000,
            1500,
            2000,
            3000,
            5000,
        )
    }
    if reference is None:
        order5 = np.argsort(-s5)
        h = np.bincount(seg, weights=rows.loss.to_numpy(float) < b.f.bounds.CAP)
        pair_n = (n * (n - 1) - h * (h - 1)) / 2
        np.testing.assert_equal(pair_n.sum(), base["pairs"])
        for t in (30, 50):
            target = score > t
            for name, k in [
                ("count", target.sum()),
                ("pairs", np.argmin(np.abs(pair_n[order5].cumsum() - pair_n[target].sum())) + 1),
            ]:
                cuts[name + str(t)] = float(s5[order5[k]])
        cuts["allfar"] = float(np.nextafter(s5[worst], 0))
    else:
        cuts = reference["five_cuts"]
    report["five_cuts"] = cuts
    held5 = {k: loo(rows, z, seg, plays, five, inc5, 5.0) for k, z in tails.items()}
    for name, limit in cuts.items():
        drop = s5 > limit
        info = evaluate("five" + name, ~drop[seg])
        info.update(
            dropped=int(drop.sum()),
            dominated=int((drop & (peak5 >= 0.9 * five)).sum()),
            loo={k: audit_loo(z, held5[k], limit, seg) for k, z in tails.items()},
        )
        if name in ("30", "50", "100", "200", "300", "500", "1000", "count30", "pairs30", "allfar"):
            keep, saved = targeted(rows, seg, plays, five, inc5, peak5, limit)
            single = evaluate("five_one" + name, keep)
            single["singles"] = saved
    print(part, report["min_far"], cuts, flush=True)
    for key, a in report["arms"].items():
        if not key.startswith("five"):
            continue
        print(
            part,
            key,
            base["periods"] - a["periods"],
            *[round(100 - 100 * a[k] / base[k], 2) for k in ["pairs", "mass", "dan"]],
            *[f"{a[j]['r']}/{a[j]['pairs']} {100 * (a[j]['rate'] or 0):.2f}%" for j in ["mid", "far"]],
            a.get("dominated"),
            flush=True,
        )
    return report


if __name__ == "__main__":
    train = analyze("train")
    val = analyze("val", train)
    OUT.write_text(json.dumps(dict(train=train, val=val), indent=2, allow_nan=False) + "\n")
