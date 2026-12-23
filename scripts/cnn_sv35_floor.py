"""Frozen HA50 floor sensitivity and large-gap reversal diagnostics. Train and val only."""

from pathlib import Path
import json
import sys
import tarfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_open_bounds as bounds
from scripts import cnn_sv35_mod_preview as mods
from scripts import cnn_sv35_nocap_repeat as repeat

p4, gap = bounds.p4, bounds.gap
FLOORS = (90, 91, 91.5, 92, 92.5, 93, 94, 95, 95.5, 96, 96.5, 97, 98)
OUT = bounds.OUT.with_name("floor.json")


def far_pairs(rows, scores, *, min_gap=6):
    d = rows.beatmap_id.map(scores).to_numpy()
    if not np.isfinite(d).all():
        raise ValueError("Incomplete HA50 predictions")
    groups = [idx for idx in rows.groupby(bounds.KEY[:2], sort=False).indices.values() if len(idx) > 1]
    parts = []
    for i, j in bounds.pair_blocks(groups):
        delta = d[j] - d[i]
        far = abs(delta) >= min_gap
        parts.append(np.stack([np.where(delta > 0, i, j)[far], np.where(delta > 0, j, i)[far]]))
    e, h = np.concatenate(parts, axis=1)
    ell = rows.loss.to_numpy(float)
    return pd.DataFrame(
        dict(
            easy=e,
            hard=h,
            account=rows.player_id_base.to_numpy()[e],
            rev=(1 + np.sign(ell[e] - ell[h])) / 2,
            gap=d[h] - d[e],
        )
    )


def rule(rows, pairs, mode, threshold):
    ell = rows.loss.to_numpy(float)
    high, low = ell < bounds.CAP, ell >= np.log1p(-threshold / 100)
    seg = rows.groupby(bounds.KEY[:2], sort=False).ngroup().to_numpy()

    def count(mask):
        return np.bincount(seg[mask], minlength=seg.max() + 1)

    passed = ell <= np.log1p(-0.965)
    valid = np.ones_like(low) if mode == "paired" else ~low
    if mode == "hybrid":
        # Keep the existing >90% record floor and vary only the LL pair mask.
        valid = ell < bounds.FLOOR
    if mode == "a995":
        valid &= ~high
    if mode not in ("a995", "high", "paired", "hybrid"):
        raise ValueError(mode)
    n = count(valid)
    p = count(valid & passed)
    nh = count(valid & high)
    nl = count(valid & low)
    number = n * (n - 1) // 2 - nh * (nh - 1) // 2 - nl * (nl - 1) // 2
    dan = p * (n - p) - count(valid & low & passed) * count(valid & low & ~passed)
    e, h = pairs.easy.to_numpy(), pairs.hard.to_numpy()
    keep = valid[e] & valid[h] & ~(high[e] & high[h]) & ~(low[e] & low[h])
    t = pairs.loc[keep].copy()
    t["w"] = 2 / (n[seg[e[keep]]] - 1)
    t["wr"] = t.w * t.rev
    mass = 2 * number / np.maximum(n - 1, 1)
    k = np.minimum(n, 6)
    m = k * (k - 1) // 2
    den = (mass * m).sum()
    report = dict(
        pairs=int(number.sum()),
        dan=int(dan.sum()),
        charts=int(rows.loc[valid & (number[seg] > 0), "beatmap_id"].nunique()),
        far=gap.describe(t),
        per10k=1e4 * t.wr.sum() / mass.sum(),
        per10k_draws=1e4 * (t.wr * m[seg[e[keep]]]).sum() / den,
    )
    return report, t


def raw_matches(stream, wanted, found):
    users = {u for u, chart, time in wanted}
    for line in stream:
        if not line.startswith(b"INSERT INTO"):
            continue
        for row in line.split(b"VALUES (", 1)[1].rstrip(b");\n").split(b"),("):
            _, c, u, rest = row.split(b",", 3)
            if u not in users:
                continue
            fields = rest.split(b",")
            key = (u, c, fields[11].strip(b"'"))
            if key not in wanted or int(fields[10]) & ~mods.NEUTRAL:
                continue
            idx, loss = wanted[key]
            a, b, d, miss, g, k = map(int, fields[3:9])
            n = a + b + d + miss + g + k
            num = 50 * a + 100 * b + 300 * (d + g) + 200 * k
            if n and np.float32(np.log1p(-(num + 250) / (300 * (n + 1)))) == loss:
                found[idx] = (n, num / (300 * n), miss, a, b, k, g)


def sql_audit(rows, t):
    """Verify the actual judgements of val reversals, without writing individual plays."""
    yes = t.loc[t.rev == 1]
    indices = np.union1d(yes.easy, yes.hard)
    wanted = {
        (str(r.player_id_base).encode(), str(r.beatmap_id).encode(), str(r.timestamp).encode()): (
            r.Index,
            r.loss,
        )
        for r in rows.loc[indices].itertuples()
    }
    found = {}
    with mods.RAW.open("rb") as stream:
        raw_matches(stream, wanted, found)
    n10k = len(found)
    if n10k < len(indices):
        # The remaining account appears in the July random snapshot.
        path = p4.ROOT / "data/raw/2026_07_13_performance_mania_random_10000.tar.bz2"
        with tarfile.open(path, mode="r|bz2", bufsize=1024 * 1024) as archive:
            for member in archive:
                if member.name.endswith("/osu_scores_mania_high.sql"):
                    raw_matches(
                        archive.extractfile(member),
                        {k: v for k, v in wanted.items() if v[0] not in found},
                        found,
                    )
                    break
    raw = pd.DataFrame.from_dict(
        found, orient="index", columns=["n", "acc", "miss", "meh", "ok", "good", "perfect"]
    )
    notes = rows.beatmap_id.map(p4.chart_table().notes)
    records = dict(
        endpoints=len(indices),
        matched_10k=n10k,
        matched=len(found),
        note_count_match=int((raw.n == notes.loc[raw.index]).sum()),
    )
    for key, subset in (
        ("paired", yes),
        ("a995", yes[(rows.band.values[yes.easy] == "M") & (rows.band.values[yes.hard] == "M")]),
        ("low", yes[rows.band.values[yes.easy] == "L"]),
    ):
        a = raw.reindex(subset.easy).reset_index(drop=True)
        b = raw.reindex(subset.hard).reset_index(drop=True)
        ok = a.n.notna() & b.n.notna()
        records[key] = dict(
            verified=int(ok.sum()),
            still_reverse=int((a.acc < b.acc).sum()),
            easy_miss=int(((a.miss > 0) & ok).sum()),
            easy_more_miss_share=int((a.miss / a.n > b.miss / b.n).sum()),
            easy_fewer_perfect_share=int((a.perfect / a.n < b.perfect / b.n).sum()),
            easy_no_miss=int(((a.miss == 0) & ok).sum()),
        )
    return records


def val_source():
    ds = p4.evaluation("val")
    scores, hashes = gap.ha.load(ds, p4.ChartCache().frames)
    return dict(zip(ds.ids, scores["ensemble"], strict=True)), hashes


def sweep(rows, t, part):
    previous = json.loads(bounds.OUT.read_text())[part]["arms"]
    result = {}
    for mode in ("a995", "high", "paired", "hybrid"):
        block = result[mode] = {}
        ref = previous["high" if mode == "hybrid" else mode]
        for threshold in FLOORS:
            rec, sel = rule(rows, t, mode, threshold)
            if threshold == 90:
                base = sel
                assert rec["pairs"] == ref["pairs"]
                assert rec["dan"] == ref["dan_pairs"]
                assert len(sel) == ref["gap6"]["pairs"]
                np.testing.assert_allclose(rec["far"]["rate"], ref["gap6"]["rate"])
                np.testing.assert_allclose(rec["per10k_draws"], ref["per10k_retained_draws"])
            elif threshold in (91, 91.5, 92, 92.5, 93, 94, 95, 96, 96.5) and part == "val":
                rec["delta"] = gap.contrast(base, sel)
            if 90 < threshold <= 93:
                dropped = base[~base.index.isin(sel.index)]
                rev = dropped[dropped.rev == 1]
                top = base.groupby("account").rev.sum().nlargest(2).index
                rec["removed_vs_90"] = dict(
                    far=gap.describe(dropped),
                    from_top_two=int(rev.account.isin(top).sum()),
                    maximum_per_account=int(rev.account.value_counts().max()) if len(rev) else 0,
                    maximum_per_easy=int(rev.easy.value_counts().max()) if len(rev) else 0,
                    remaining_without_two=gap.describe(sel[~sel.account.isin(top)]),
                )
            block[str(threshold)] = rec
            g = rec["far"]
            print(
                part,
                mode,
                threshold,
                rec["pairs"],
                rec["dan"],
                rec["charts"],
                len(sel),
                g["reversals"],
                round(g["rate"] * 100, 3),
                round(rec["per10k_draws"], 2),
                flush=True,
            )
    return result


def train_source():
    return pd.concat(
        [
            pd.read_csv(
                gap.ha.du.ROOT / "extension/50" / str(s) / "train_scores.csv", float_precision="round_trip"
            )
            .set_index("beatmap_id", verify_integrity=True)
            .score
            for s in range(3)
        ],
        axis=1,
    ).mean(axis=1, skipna=False)


def check_order(rows, dirs):
    data = []
    for folder in dirs:
        path = folder / "val_scores.csv"
        meta = json.loads((folder / "result.json").read_text())
        if gap.ha.ext.sha(path) != meta["files"][path.name]:
            raise ValueError(path)
        scores = (
            pd.read_csv(path, float_precision="round_trip")
            .set_index("beatmap_id", verify_integrity=True)
            .score
        )
        data.append(rows.beatmap_id.map(scores).to_numpy())
    mean = np.mean(data, axis=0)
    assert np.isfinite(mean).all()
    return mean


def mechanisms(rows, t, part):
    ell = rows.loss.to_numpy(float)
    acc = 100 * (1 - np.exp(ell))
    ts = rows.timestamp.to_numpy()
    n = rows.n_plays.to_numpy()
    result = {}
    if part == "val":
        root = p4.RUN_DIR
        other = {
            "L": check_order(
                rows, [bounds.nocap.RUN_DIR / "budget/L/0", root / "old90/L/1", root / "old90/L/2"]
            ),
            "A2": check_order(rows, [root / "backbone/A2-160/Old90" / str(i) for i in range(3)]),
            "star": rows.beatmap_id.map(
                pd.read_csv(p4.ROOT / "data/processed/beatmap_meta_full.csv").set_index("beatmap_id").star
            ).to_numpy(),
        }
        attempts = repeat.histories(rows)
        first2 = attempts[:, :2].min(axis=1)
        worst2 = attempts[:, :2].max(axis=1)
        notes = rows.beatmap_id.map(p4.chart_table().notes).to_numpy()
    for mode in ("a995", "high", "paired"):
        _, z = rule(rows, t, mode, 90)
        y = z[z.rev == 1]
        e, h = y.easy.to_numpy(), y.hard.to_numpy()
        dt = (ts[h] - ts[e]) / np.timedelta64(1, "D")
        counts = y.groupby("account").size().nlargest(2)
        info = result[mode] = dict(
            reversed=len(y),
            accounts=len(y.account.unique()),
            easy=len(np.unique(e)),
            top_two_counts=counts.tolist(),
            top_two_weight=float(y[y.account.isin(counts.index)].w.sum() / y.w.sum()),
            top_two_by_weight=float(y.groupby("account").w.sum().nlargest(2).sum() / y.w.sum()),
            hard_earlier=int((dt < 0).sum()),
            over30d=int((abs(dt) > 30).sum()),
            within7d=int((abs(dt) <= 7).sum()),
            median_days=float(np.median(abs(dt))),
            median_acc_diff=float(np.median(acc[h] - acc[e])),
            over1pp=int((acc[h] - acc[e] >= 1).sum()),
            over3pp=int((acc[h] - acc[e] >= 3).sum()),
            n_easy_2=int((n[e] == 2).sum()),
            n_hard_more=int((n[h] > n[e]).sum()),
            median_attempts=[float(np.median(n[j])) for j in (e, h)],
        )
        days = abs((ts[z.hard] - ts[z.easy]) / np.timedelta64(1, "D"))
        info["intervals"] = {str(k): gap.describe(z[days <= k]) for k in (1, 7, 30, 90, 180)}
        if part != "val":
            continue
        info.update(
            other_order={key: int((d[h] > d[e]).sum()) for key, d in other.items()},
            all_agree=int(np.logical_and.reduce([d[h] > d[e] for d in other.values()]).sum()),
            first2_retained=int((first2[h] < first2[e]).sum()),
            both_hard_better=int((worst2[h] < first2[e]).sum()),
            short_easy=int((notes[e] <= 100).sum()),
        )
        info["top_examples"] = []
        for u in counts.index:
            cluster = y[y.account == u]
            ce, ch = cluster.easy.unique(), cluster.hard.unique()
            lag = (ts[cluster.hard] - ts[cluster.easy]) / np.timedelta64(1, "D")
            info["top_examples"].append(
                dict(
                    pairs=len(cluster),
                    easy=len(ce),
                    hard=len(ch),
                    easy_span=float(np.ptp(ts[ce]) / np.timedelta64(1, "D")),
                    hard_span=float(np.ptp(ts[ch]) / np.timedelta64(1, "D")),
                    min_lag=float(lag.min()),
                    max_lag=float(lag.max()),
                    easy_acc=[float(acc[ce].min()), float(acc[ce].max())],
                    hard_acc=[float(acc[ch].min()), float(acc[ch].max())],
                )
            )
        # Have other players posted a higher best on that exact easy chart?
        # Aggregate only over records from different accounts in this validation cohort.
        peer = rows.assign(acc=acc).groupby("beatmap_id")
        diffs = {}
        for ix in np.unique(e):
            rec = rows.loc[ix]
            peers = peer.get_group(rec.beatmap_id)
            a = peers[peers.player_id_base != rec.player_id_base].groupby("player_id_base").acc.max()
            if len(a) >= 5:
                diffs[ix] = float(a.median() - acc[ix])
        info["peer"] = dict(
            covered=len(diffs),
            below=int(sum(v > 0 for v in diffs.values())),
            median_pp=float(np.median(list(diffs.values()))),
        )
    return result


def temporal_cases(rows, t):
    """Describe the two accounts with the most reversals in the original val, no identifiers."""
    _, old = rule(rows, t, "a995", 90)
    y = old[old.rev == 1]
    ids = y.groupby("account").size().nlargest(2).index
    plays = pd.read_parquet(
        gap.RAW,
        columns=["player_id", "beatmap_id", "timestamp", "loss"],
        filters=[("player_id", "in", ids.tolist()), ("beatmap_id", "in", rows.beatmap_id.unique().tolist())],
    )
    meta = pd.read_csv(p4.ROOT / "data/processed/beatmap_meta_full.csv").set_index("beatmap_id")
    plays["star"] = plays.beatmap_id.map(meta.star)
    plays["acc"] = 100 * (1 - np.exp(plays.loss.astype(float)))
    cases = []
    for u in ids:
        ep = rows.loc[y[y.account == u].easy.unique()]
        first, last = ep.timestamp.min(), ep.timestamp.max()
        s = plays[plays.player_id == u].sort_values("timestamp")
        during = s[
            s.beatmap_id.isin(ep.beatmap_id) & s.timestamp.between(first - pd.Timedelta(hours=1), last)
        ]

        def example(df):
            if not len(df):
                return None
            r = df.iloc[0]
            return [
                round((r.timestamp - first).total_seconds() / 86400, 3),
                round(float(r.star), 3),
                round(float(r.acc), 3),
            ]

        cases.append(
            dict(
                plays=len(during),
                max_star=float(during.star.max()),
                min_star=float(during.star.min()),
                previous_99=example(s[(s.timestamp < first) & (s.acc >= 99) & (s.star > 3)].iloc[::-1]),
                next_99=example(s[(s.timestamp > last) & (s.acc >= 99) & (s.star > 3)]),
            )
        )
    without = {}
    for mode in ("a995", "high", "paired"):
        without[mode] = {}
        for pct in (90, 95, 96):
            _, chunk = rule(rows, t, mode, pct)
            without[mode][str(pct)] = gap.describe(chunk[~chunk.account.isin(ids)])
    return dict(cases=cases, without_two=without)


def main():
    scores, hashes = val_source()
    prev = json.loads(bounds.OUT.read_text())
    if hashes != prev["ha50"] or gap.ha.ext.sha(gap.RAW) != prev["step0_sha256"]:
        raise ValueError("Different model or raw scores")
    report = dict(ha50=hashes, step0_sha256=prev["step0_sha256"])
    for part, d in (("val", scores), ("train", train_source())):
        rows = bounds.restore(part)
        t = far_pairs(rows, d)
        result = report[part] = dict(sweep=sweep(rows, t, part), mechanisms=mechanisms(rows, t, part))
        if part == "val":
            result["temporal"] = temporal_cases(rows, t)
            _, selected = rule(rows, t, "paired", 90)
            result["sql"] = sql_audit(rows, selected)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
