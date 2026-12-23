"""Local, account-cross-fitted warmup weights. Export no records or comparison labels."""

import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_plan as g, cnn_sv35_warmup_density_audit as audit

train = g.train
ROOT = g.p4.RUN_DIR / "gap_order/residual90"
PLAN = ROOT / "plans"
ARMS = ("Residual", "Confidence", "Random")


def features(ids):
    charts = g.p4.chart_table().loc[ids]
    dur, nps, peak, holds = audit.features(charts)
    return np.column_stack(
        [np.log(dur), np.log(nps), np.log(peak), charts.od.to_numpy(), holds]
    )


def fit():
    (a, b, f, y, w), rows, _ = g.lam.c.read()
    ids = np.sort(rows.beatmap_id.unique())
    assert (
        g.p4.rows_hash(rows[g.clean.load_records("train").columns])
        == g.clean.manifest()["train"]
    )
    x = features(ids)
    mu, sd = x.mean(0), x.std(0)
    x = (x - mu) / sd
    theta = []
    for k in range(6):
        use = (f != k) & (f != (k + 1) % 5) if k < 5 else np.ones(len(f), bool)
        delta = x[b[use]] - x[a[use]]
        wt = w[use] / w[use].sum()
        yy = y[use]

        def objective(t):
            z = delta @ t
            return wt @ (np.logaddexp(0.0, z) - yy * z), delta.T @ (
                wt * (expit(z) - yy)
            )

        r = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS")
        assert r.success
        theta.append(r.x)
    s = np.array(theta[:5]) @ x.T
    train.dump(
        ROOT / "simple.json",
        dict(mu=mu.tolist(), sd=sd.tolist(), theta=np.array(theta).tolist()),
    )
    return s


def masks(seed, ctx, s, ref):
    raw, rows, sizes, drop, lookup, table, policy, _ = ctx
    cut = ref["steps"][0]
    with patch.object(g.base, "batch", lambda groups, charts, loss: groups):
        groups, _, _ = g.base.replay(raw, sizes, drop, seed, cut)
    fold, ch = rows.fold.to_numpy(), rows.chart.to_numpy()
    pools = g.lam.cells(rows)
    chart_ids = rows.beatmap_id.to_numpy()
    fam = g.p4.chart_table().loc[np.sort(np.unique(chart_ids))].beatmapset_id.to_numpy()
    loss = rows.loss.to_numpy(float)
    d, v, n, beta = table
    batches = []
    masks = []
    diagnostics = []
    rng = np.random.default_rng([20261223, seed])
    for step, orig in enumerate(groups["C"]):
        batch = []
        pairs = []
        for slot, r in enumerate(orig):
            a, _ = g.draw(
                lookup[r],
                np.random.default_rng([20261221, seed, step, slot]),
                fold,
                ch,
                pools,
                table,
                policy,
            )
            batch.append(a)
            i, j = g.base.TRI[len(a)]
            pairs.append((ch[a[i]], ch[a[j]], fold[a[i]]))
        row = g.base.batch(batch, chart_ids, loss)
        batches.append(row)
        i, j, f = np.concatenate(pairs, axis=1)
        z = beta[f] * (d[f, j] - d[f, i]) * np.sqrt(2 / (v[f, i] + v[f, j]))
        confidence = expit(abs(z))
        supported = (n[f, i] > 0) & (n[f, j] > 0)
        reliable = supported & (confidence >= 0.8) & (fam[i] != fam[j])
        difficult = abs(s[f, j] - s[f, i]) <= np.log(1.5)
        target = reliable & difficult
        w = row[-1]
        # Keep the exact multiset of weights per batch. Confidence matches bins of width .05.
        matched = target.copy()
        random = target.copy()
        for group in (np.rint(0.25 / w).astype(int),):
            for key, mask in [
                (group, random),
                (
                    group * 10
                    + np.where(
                        reliable,
                        np.minimum(4, 1 + np.floor((confidence - 0.8) * 20)),
                        0,
                    ),
                    matched,
                ),
            ]:
                for k in np.unique(key[target]):
                    where = key == k
                    mask[where] = rng.permutation(target[where])
        assert not np.any(matched & ~reliable)
        masks.append(np.stack([target, matched, random]))
        diagnostics.append((confidence, reliable, difficult, target))
    assert train.plan_digest(batches) == ref["warm"]
    return batches, masks, diagnostics


def weights(w, mask, step, cut):
    alpha = min(0.5, (cut - 1 - step) / cut)
    if not mask.any() or alpha == 0:
        return w.copy()
    mix = w.astype(float) * mask
    return ((1 - alpha) * w.astype(float) + alpha * mix / mix.sum()).astype(np.float32)


def main():
    os.umask(0o077)
    PLAN.mkdir(parents=True, exist_ok=True)
    s = fit()
    ctx = g.inputs()
    info = {}
    stats = {}
    for seed in range(3):
        key = str(seed)
        ref = g.read(g.L1_META)["plans"][key].copy()
        ref["warm"] = g.read(g.p4.RUN_DIR / "lambda30/L1/A" / key / "warm/config.json")[
            "plan"
        ]
        batches, flags, diags = masks(seed, ctx, s, ref)
        cut = len(batches)
        arrays = {}
        info[key] = {}
        for idx, arm in enumerate((*ARMS, "Base")):
            new = []
            mass = []
            for step, (row, options, diag) in enumerate(
                zip(batches, flags, diags, strict=True)
            ):
                w = row[-1]
                nw = weights(w, options[idx], step, cut) if idx < 3 else w
                assert np.isclose(nw.sum(), 1.0) and nw.min() > 0
                if idx < 3:
                    np.testing.assert_array_equal(
                        np.sort(nw), np.sort(weights(w, options[0], step, cut))
                    )
                new.append((*row[:-1], nw))
                mass.append([*(float(nw @ v) for v in diag), float(nw @ nw)])
            if arm != "Base":
                arrays[arm] = np.concatenate([x[-1] for x in new])
            info[key][arm] = train.plan_digest(new)
            stats[f"{seed}.{arm}"] = dict(
                first=np.mean(mass[: cut // 2], axis=0).tolist(),
                all=np.mean(mass, axis=0).tolist(),
                empty=sum(not opt[0].any() for opt in flags),
            )
            print(seed, arm, stats[f"{seed}.{arm}"], flush=True)
        path = PLAN / f"{seed}.npz"
        np.savez_compressed(path, **arrays)
        info[key].update(sha=train.digest(path), baseline=ref["digest"])
    train.dump(
        ROOT / "audit.json",
        dict(
            columns=[
                "confidence",
                "reliable",
                "simple_uncertain",
                "residual",
                "sum_w2",
            ],
            values=stats,
        ),
    )
    train.dump(
        PLAN / "manifest.json",
        dict(
            plans=info,
            planner=train.digest(__file__),
            oracle=train.digest(g.ORACLE),
            simple=train.digest(ROOT / "simple.json"),
            train=g.clean.manifest()["train"],
        ),
    )


if __name__ == "__main__":
    main()
