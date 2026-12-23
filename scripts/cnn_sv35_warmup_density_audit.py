"""Training-only diagnostic of set membership, note density and out-of-fold agreement."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_plan as plan
from dcr import cnn_p4_period_c as clean

p4 = plan.p4


def features(charts):
    path = p4.RUN_DIR / "htdt/remote/events.npz"
    assert (
        plan.train.digest(path)
        == plan.read(p4.RUN_DIR / "factor50/D/bt/0/config.json")["events"]
    )
    with np.load(path) as tab:
        ind = pd.Index(tab["ids"]).get_indexer(charts.index)
        assert (ind >= 0).all()
        off, ev = tab["offsets"], tab["events"]
        dur, peak, holds = [], [], []
        for i in ind:
            t, _, tail = ev[off[i] : off[i + 1]].T
            dur.append((max(t[-1], tail.max()) - t[0]) / 1000)
            holds.append((tail >= 0).mean())
            # Windows [t, t+2s), starting at the first note at a given time.
            peak.append((np.searchsorted(t, t + 2000) - np.arange(len(t))).max() / 2)
        np.testing.assert_array_equal(np.diff(off)[ind], charts.notes.to_numpy())
    assert min(dur) > 0
    return np.array(dur), charts.notes.to_numpy() / dur, np.array(peak), np.array(holds)


def baseline(a, b, f, y, w, x):
    """Linear BT with five coarse features, excluding the scored players' fold."""
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    margin = np.zeros(len(a))
    for k in range(5):
        tr = (f != k) & (f != (k + 1) % 5)
        wt = w[tr] / w[tr].sum()
        yy = y[tr]
        delta = x[b[tr]] - x[a[tr]]

        def loss(theta):
            pred = delta @ theta
            return wt @ (np.logaddexp(0.0, pred) - yy * pred), delta.T @ (
                wt * (expit(pred) - yy)
            )

        fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="BFGS")
        assert fit.success
        score = x @ fit.x
        mask = f == k
        margin[mask] = score[b[mask]] - score[a[mask]]
    return margin


def main():
    (a, b, f, y, w), rows, ha = plan.lam.c.read()
    assert (
        p4.rows_hash(rows[clean.load_records("train").columns])
        == clean.manifest()["train"]
    )
    ids = np.sort(rows.beatmap_id.unique())
    charts = p4.chart_table().loc[ids]
    assert (charts.split == "train").all()
    count = charts.groupby("beatmapset_id").size()
    fam = charts.beatmapset_id.to_numpy()
    dur, nps, peak, holds = features(charts)
    od = charts.od.to_numpy()
    simple = baseline(
        a,
        b,
        f,
        y,
        w,
        np.column_stack((np.log(dur), np.log(nps), np.log(peak), od, holds)),
    )
    assert plan.train.digest(plan.ORACLE) == plan.read(plan.L1_META)["oracle"]
    with np.load(plan.ORACLE) as tab:
        d, u, n, beta = [tab[k] for k in ("d", "u", "count", "beta")]
    assert d.shape == (5, len(ids))
    support = (n[f, a] > 0) & (n[f, b] > 0)
    v = np.exp(2 * u)
    z = beta[f] * (d[f, b] - d[f, a]) * np.sqrt(2 / (v[f, a] + v[f, b]))

    def close(x, r):
        return np.maximum(x[a], x[b]) <= r * np.minimum(x[a], x[b])

    same = fam[a] == fam[b]
    near = close(nps, 1.1)
    aligned = close(dur, 1.25) & (abs(od[a] - od[b]) <= 0.5)
    match = near & aligned & close(peak, 1.1)
    rated = support & (abs(z) >= np.log(4))
    gap = abs(ha[b] - ha[a])
    hard = (gap >= 2) & (gap < 4)
    yt = np.sign(y - 0.5)
    density = np.sign(nps[b] - nps[a])
    oracle = np.sign(z)
    keys = np.minimum(a, b).astype("int64") * len(ids) + np.maximum(a, b)

    def summarize(mask):
        def acc(x, m):
            return (
                float(np.average((1 + x[m] * yt[m]) / 2, weights=w[m]))
                if m.any()
                else None
            )

        return dict(
            rows=int(mask.sum()),
            mass=float(w[mask].sum() / w.sum()),
            distinct_pairs=len(np.unique(keys[mask])),
            charts=len(np.unique(np.r_[a[mask], b[mask]])),
            density=acc(density, mask),
            simple=acc(np.sign(simple), mask),
            oracle=acc(oracle, mask & support),
            gap24_mass=float(w[mask & hard].sum() / w[mask].sum())
            if mask.any()
            else None,
        )

    report = dict(
        charts=len(ids),
        sets=len(count),
        multi=int((count > 1).sum()),
        same_possible=int((count * (count - 1) // 2).sum()),
        groups={},
    )
    for k, m in {
        "all": np.ones(len(a), bool),
        "same": same,
        "same24": same & hard,
        "gap24": hard,
        "rated": rated,
        "rated_same": rated & same,
        "rated_near": rated & near,
        "rated_near_cross": rated & near & ~same,
        "rated_matched": rated & match,
        "rated_matched_cross": rated & match & ~same,
        "rated_matched_same": rated & match & same,
        "rated_simple_uncertain": rated & ~same & (abs(simple) <= np.log(1.5)),
        "rated_simple_opposite": rated & ~same & (simple * oracle < -np.log(1.5)),
        "rated_simple_matched": rated & ~same & match & (abs(simple) <= np.log(1.5)),
        "rated_conflict": rated & ~near & (density * oracle < 0),
        "rated_conflict_aligned": rated & ~near & (density * oracle < 0) & aligned,
        "rated_agree_aligned": rated & ~near & (density * oracle > 0) & aligned,
    }.items():
        report["groups"][k] = summarize(m)
    print(json.dumps(report, indent=2))
    plan.train.dump(p4.RUN_DIR / "gap_order/warmup_density.json", report)


if __name__ == "__main__":
    main()
