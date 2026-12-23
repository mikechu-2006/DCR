"""Train-only Oracle proposal vs HA50 Gentle. No labels enter a pair's local preference."""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_combo92_gap as gap
from scripts import cnn_sv35_oracle_sampling_fit as fit

po = fit.po
CUTS = [0.5, 1.0, 3.0]
PROPOSALS = 80000


def geometry(delta, ui, uj, beta):
    vi, vj = np.exp(2 * ui), np.exp(2 * uj)
    h = beta * np.sqrt(2 / (vi + vj))
    z = delta * h
    ai = vi / (vi + vj)
    # Jacobian of the logit with respect to (di,dj,ui,uj) is (-h,h,-z*ai,-z*(1-ai)).
    return h, z, ai


def info(h, z, ai):
    v = expit(z) * expit(-z)
    return 2 * h * h * v, z * z * (ai**2 + (1 - ai) ** 2) * v


def raw_scores(dinfo, uinfo, md, mu):
    return {
        "difficulty": np.sqrt(dinfo / md),
        "scale": np.sqrt(uinfo / mu),
        "joint": np.sqrt(0.5 * (dinfo / md + uinfo / mu)),
    }


def proposals(g, ok, di, ui, moments):
    scores = raw_scores(di, ui, moments["md"], moments["mu"])
    # Normalize on covered pairs only. Uncovered pairs retain their exact base mass.
    result = {
        name: np.where(ok, arr / moments[name], 1.0) for name, arr in scores.items()
    }
    result.update(
        base=np.ones_like(g), gentle=gap.preference(g, "gentle") / moments["gentle"]
    )
    result["mix25"] = 0.25 + 0.75 * result["joint"]
    return result


def fetch(protocol):
    with np.load(fit.ROOT / (protocol + ".npz")) as tab:
        for k, v in fit.metadata(protocol).items():
            assert tab[k].item() == v
        d, u, count, beta = [tab[k] for k in ("d", "u", "count", "beta")]
    table = (d, u, count, beta)
    if protocol == "a995_c":
        from scripts import cnn_sv35_period_c_oracle as period_c

        edges, rows, ha = period_c.read()
        assert d.shape == u.shape == count.shape == (po.K, len(ha))
        assert np.isfinite(ha).all()
        return edges, rows, table, ha
    a, b, y, w, user, fold, n = po.read(protocol)
    if protocol == "a995":
        rows = po.p4.load_records("train")
        rows["high"] = False
    else:
        rows, _ = po.combo.load("train")
        del _
    ids = np.sort(rows.beatmap_id.unique())
    assert d.shape == u.shape == count.shape == (po.K, n) and n == len(ids)
    ha = gap.train_scores().loc[ids].to_numpy()
    assert np.isfinite(ha).all()
    rows["chart"] = np.searchsorted(ids, rows.beatmap_id)
    rows["fold"] = fold[pd.factorize(rows.player_id_base, sort=True)[0]]
    assert rows.groupby("player_id").fold.nunique().max() == 1
    return (a, b, fold[user], y, w), rows, table, ha


def features(a, b, f, table, ha):
    d, u, count, beta = table
    ok = (count[f, a] > 0) & (count[f, b] > 0)
    h, z, ai = geometry(d[f, b] - d[f, a], u[f, a], u[f, b], beta[f])
    return abs(ha[b] - ha[a]), ok, h, z, ai


def exact(edges, table, ha, protocol):
    a, b, f, y, w = edges
    w = w / w.sum()
    g, ok, h, z, ai = features(a, b, f, table, ha)
    di, ui = info(h, z, ai)
    mask = w * ok
    covered = mask.sum()
    mask /= covered
    md, mu = mask @ di, mask @ ui
    moments = dict(md=md, mu=mu, gentle=w @ gap.preference(g, "gentle"))
    for name, r in raw_scores(di, ui, md, mu).items():
        moments[name] = mask @ r
    # Only diagnostics use the held-out directions, after the proposal is determined.
    pred = (di / md + ui / mu) * 0.5
    obs = (
        (expit(z) - y) ** 2
        * (2 * h * h / md + z * z * (ai * ai + (1 - ai) ** 2) / mu)
        * 0.5
    )
    nll = mask @ (np.logaddexp(0, z) - z * y)
    ref = json.loads((po.ROOT / (protocol + ".json")).read_text())["results"]["all"]
    np.testing.assert_allclose(
        [nll, covered], [ref["nll"]["du_bt"], ref["weight"]], atol=1e-10, rtol=1e-9
    )
    bins = np.searchsorted(CUTS, g, side="right")
    out = dict(pairs=len(a), covered=covered, nll=nll, moments=moments, policies={})
    for k, r in proposals(g, ok, di, ui, moments).items():
        np.testing.assert_allclose(w @ r, 1.0, atol=1e-10)
        entry = out["policies"][k] = dict(
            mass=np.bincount(bins, weights=w * r).tolist(),
            min_ratio=r.min(),
            max_ratio=r.max(),
            fisher_d=(mask * r) @ di / md,
            fisher_u=(mask * r) @ ui / mu,
        )
        if k not in ("scale", "difficulty"):
            entry.update(
                model_second=(mask / r) @ pred / (mask @ pred),
                observed_second=(mask / r) @ obs / (mask @ obs),
            )
    if protocol == "combo92":
        old = json.loads(gap.OUT.read_text())["exact"]
        for k in ("base", "gentle"):
            vals = old[k]["share"]["mass"]
            np.testing.assert_allclose(
                out["policies"][k]["mass"],
                [vals[0], vals[1], sum(vals[2:4]), sum(vals[4:])],
            )
    return out


def groups(rows, seed, n_draw):
    # Base distribution over groups, same law as Combo92.plan_for. A995 has no high flags.
    rows = rows.sort_values(["player_id", "beatmap_id"])
    tab = rows.groupby("player_id").high.agg(["size", "sum"])
    n, h = tab["size"].to_numpy(), tab["sum"].to_numpy()
    start = np.cumsum(n) - n
    prob = (n * (n - 1) - h * (h - 1)) / np.maximum(1, n - 1)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(n), size=n_draw, p=prob / prob.sum())
    high = rows.high.to_numpy()
    index = np.empty((n_draw, 6), np.int32)
    index.fill(-1)
    tri = {k: np.triu_indices(k, 1) for k in range(2, 7)}
    for t, g in enumerate(chosen):
        k = min(6, n[g])
        i, j = tri[k]
        while True:
            idx = start[g] + rng.choice(n[g], size=k, replace=False)
            if rng.random() * len(i) < np.count_nonzero(~(high[idx[i]] & high[idx[j]])):
                index[t, :k] = idx
                break
    i, j = tri[6]
    a, b = index[:, i], index[:, j]
    group, col = np.nonzero((b >= 0) & ~(high[a] & high[b]))
    left, right = a[group, col], b[group, col]
    assert np.all(np.bincount(group, minlength=n_draw) > 0)
    fold = rows.fold.to_numpy()
    assert np.array_equal(fold[left], fold[right])
    chart = rows.chart.to_numpy()
    loss = rows.loss.to_numpy(float)
    return (
        chart[left],
        chart[right],
        fold[left],
        0.5 + 0.5 * np.sign(loss[right] - loss[left]),
        group,
        6 * group + i[col],
        6 * group + j[col],
    )


def group_stats(rows, table, ha, moments, seed=1, n_draw=PROPOSALS):
    a, b, f, y, grp, i, j = groups(rows, seed, n_draw)
    g, ok, h, z, ai = features(a, b, f, table, ha)
    m = np.bincount(grp)
    # Compare the same covered group subset for all schemes. Compute shared endpoints first.
    keep = np.bincount(grp, weights=~ok) == 0
    err = expit(z) - y

    def norm2(ga, gb):
        grad = np.bincount(i, weights=ga, minlength=6 * n_draw) + np.bincount(
            j, weights=gb, minlength=6 * n_draw
        )
        return (grad.reshape(-1, 6) ** 2).sum(1) / m**2

    energy = 0.5 * (
        norm2(-err * h, err * h) / moments["md"]
        + norm2(-err * z * ai, -err * z * (1 - ai)) / moments["mu"]
    )
    bins = np.searchsorted(CUTS, g, side="right")
    out = dict(groups=n_draw, seed=seed, fully_covered=float(keep.mean()), policies={})
    for key, r in proposals(g, ok, *info(h, z, ai), moments).items():
        if key in ("scale", "difficulty"):
            continue
        avg = np.bincount(grp, weights=r) / m
        # Compute E_base[||g_group||^2 / avg] for the importance-corrected proposal.
        # Groups with any unknown Oracle endpoint are excluded from both energy integrals.
        rel = (energy[keep] / avg[keep]).sum() / energy[keep].sum()
        freq = np.bincount(bins, weights=avg[grp])
        out["policies"][key] = dict(
            group_second=rel,
            appearance=(freq / freq.sum()).tolist(),
            mean_ratio=avg.mean(),
            pairs_per_group=(avg @ m) / avg.sum(),
            max_correction=(1 / avg).max(),
        )
    return out


def main(protocol):
    edges, rows, table, ha = fetch(protocol)
    result = exact(edges, table, ha, protocol)
    del edges
    result["groups"] = group_stats(rows, table, ha, result["moments"])
    result.update(protocol=protocol, cuts=CUTS, metadata=fit.metadata(protocol))
    (fit.ROOT / (protocol + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(protocol, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", choices=["a995", "combo92", "a995_c"])
    main(parser.parse_args().protocol)
