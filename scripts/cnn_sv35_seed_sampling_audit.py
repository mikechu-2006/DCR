"""Compare gradient sampling noise with all H60 chart scores held constant."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_coverage as coverage  # noqa: E402
from scripts import cnn_sv35_seed_sampling as sampling  # noqa: E402

OUT = coverage.ROOT / "sampling"
MODES = dict(
    iid=(False, False), cdf=(True, False), cycle=(False, True), balanced=(True, True)
)


def design(data, vector, g, steps):
    rows = []
    n = data.sizes
    prob = n / n.sum()
    for groups, cap in sampling.LAYOUTS:
        k = np.minimum(n, cap)
        expected_slots = groups * (prob @ k)
        var = coverage.draw_variance(data, vector, g, cap)
        trace = var["total"] / groups
        rows.append(
            dict(
                groups=groups,
                cap=cap,
                slots=expected_slots,
                pairs=groups * (prob @ (k * (k - 1) / 2)),
                trace=trace,
                trace_per_budget=trace * expected_slots,
                within_share=var["within_share"],
                rel_rms=np.sqrt(trace / steps) / np.linalg.norm(g),
            )
        )
    return rows


def action(data, seed, steps, mode, groups=4, cap=6):
    """Vectorize upper triangles by group size for simulation, retaining row keys."""
    balance, rotate = MODES[mode]
    ns = data.sizes
    it = sampling.draws(
        ns, seed, steps, groups=groups, cap=cap, balance=balance, rotate=rotate
    )
    periods, records = zip(*it)
    p = np.concatenate(periods)
    r = np.concatenate([r for group in records for r in group])
    k = np.minimum(ns[p], cap)
    if balance:
        count = np.bincount(p, minlength=len(ns))
        target = len(p) * ns
        if (
            (count < target // ns.sum()) | (count > (target + ns.sum() - 1) // ns.sum())
        ).any():
            raise ValueError("Unbalanced player-period draw count")
    start = np.cumsum(k) - k
    if not np.array_equal(np.repeat(p, k), data.period[r]):
        raise ValueError("Foreign record")
    keys, weights = [], []
    for n in np.unique(k):
        rows = r[start[k == n, None] + np.arange(n)]
        i, j = np.triu_indices(n, 1)
        keys.append(data.pair_key(rows[:, i].ravel(), rows[:, j].ravel()))
        weights.append(np.full(len(keys[-1]), 1 / (groups * len(i)), np.float32))
    return p, r, np.concatenate(keys), np.concatenate(weights).astype(float)


def stats(data, vector, g, p, r, keys, w, steps, warm=None):
    """Aggregate an exact draw trace with repetition and native training weights."""
    np.testing.assert_allclose(w.sum(), steps, rtol=1e-7)
    full = data.full
    sampled = coverage.Comparisons(full.a[keys], full.b[keys], full.y[keys], w)
    loss, grad = sampled.loss_gradient(vector)
    unique_keys = np.unique(keys)
    row = dict(
        steps=steps,
        draws=len(p),
        record_picks=len(r),
        periods=len(np.unique(p)),
        records=len(np.unique(r)),
        charts=len(np.unique(data.chart[r])),
        pairs=len(keys),
        distinct_pairs=len(unique_keys),
        mass=coverage.mass(data, "pair", unique_keys),
        nll=loss,
        err=np.linalg.norm(grad - g),
        relative=np.linalg.norm(grad - g) / np.linalg.norm(g),
        cos=coverage.cosine(grad, g),
    )
    if warm is not None:
        row["combined_record"] = len(np.union1d(warm.keys["record"], r))
        row["combined_pair"] = len(np.union1d(warm.keys["pair"], unique_keys))
    return row


def native_stats(data, vector, g, trace, steps, warm):
    p, r, a, b, w = (np.concatenate(v) for v in zip(*trace))
    keys = data.pair_key(a, b)
    return stats(data, vector, g, p, r, keys, w.astype(float), steps, warm)


def simulate(data, vector, g, seed, steps, mode, groups=4, cap=6, warm=None):
    p, r, index, w = action(data, seed, steps, mode, groups, cap)
    row = stats(data, vector, g, p, r, index, w, steps, warm)
    k = np.minimum(data.sizes[p], cap).reshape(steps, groups).sum(axis=1)
    marker = np.repeat(np.arange(steps), k) * len(data.chart_ids) + data.chart[r]
    return dict(
        seed=seed,
        mode=mode,
        groups=groups,
        cap=cap,
        chart_forwards=len(np.unique(marker)),
        **row,
    )


def audit_native(data, rows, vector, g):
    """Compare actual locked stage and its balanced replacement at the same step count."""
    matched, layouts = [], []
    for seed in coverage.SEEDS:
        plan = coverage.p4.training_plan(seed)
        warm_steps = coverage.p4.manifest()["plans"][str(seed)]["warm"][0]
        trace = list(data.trace(plan, seed))
        warm = data.stage(trace[:warm_steps])
        steps = len(plan) - warm_steps
        joint = plan[warm_steps:]
        row = native_stats(data, vector, g, trace[warm_steps:], steps, warm)
        matched.append(
            dict(
                seed=seed,
                mode="archived",
                groups=4,
                cap=6,
                chart_forwards=sum(len(x[0]) for x in joint),
                **row,
                plan_digest=coverage.plan_digest(joint),
            )
        )
        balanced = sampling.balanced_plan(rows, seed, steps)
        check = simulate(data, vector, g, seed, steps, "balanced", warm=warm)
        if check["chart_forwards"] != sum(len(x[0]) for x in balanced):
            raise ValueError("Forward count mismatch")
        # Independently compare the training batches with the vectorized simulator.
        direct = []
        for ids, a, b, y, w in balanced:
            v = vector[np.searchsorted(data.chart_ids, ids)]
            z = v[b] - v[a]
            direct.append((np.logaddexp(0, z) - y * z) @ w)
        np.testing.assert_allclose(
            sum(direct) / sum(x[4].sum(dtype=float) for x in balanced),
            check["nll"],
            rtol=0,
            atol=1e-12,
        )
        matched.append(dict(**check, plan_digest=coverage.plan_digest(balanced)))
        for groups, cap in sampling.LAYOUTS:
            layouts.append(simulate(data, vector, g, seed, steps, "iid", groups, cap))
        print("paired", seed, matched[-1]["plan_digest"][:12], flush=True)
    return matched, layouts


def write(name, rows):
    table = pd.DataFrame(rows)
    table.to_csv(OUT / (name + ".csv"), index=False)
    return table


def prefix_noise(steps, rms_iid, rms_balanced):
    """Extrapolate noise of the mean of t steps under exchangeable draw errors.

    This requires an unexhausted permutation for every player-period. It does
    not apply after a deck boundary, or when scores vary across the steps.
    """
    ratio_sq = (rms_balanced / rms_iid) ** 2
    out = []
    lengths = sorted(
        {t for t in (1, 10, 100, 256, 1024, steps // 2, steps) if 1 <= t <= steps}
    )
    for t in lengths:
        ratio = np.sqrt(1 + (ratio_sq - 1) * (4 * t - 1) / (4 * steps - 1))
        out.append(dict(steps=t, rmse_ratio=ratio, reduction=1 - ratio))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=32)
    opts = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    rows = coverage.p4.load_records("train")
    data = coverage.TrainingSet(rows)
    vectors, hashes = coverage.baseline_scores(data)
    vector = vectors["H60_mean"]
    loss, g = data.full.loss_gradient(vector)
    fixed = round(
        np.mean(
            [
                v["end"][0] - v["warm"][0]
                for v in coverage.p4.manifest()["plans"].values()
            ]
        )
    )
    exact = write("theory", design(data, vector, g, fixed))
    print(exact.round(6).to_string(index=False), flush=True)
    matched, layouts = audit_native(data, rows, vector, g)
    table = write("paired", matched)
    print(
        table[
            [
                "mode",
                "seed",
                "record_picks",
                "records",
                "pairs",
                "distinct_pairs",
                "mass",
                "relative",
                "cos",
            ]
        ].to_string(index=False),
        flush=True,
    )
    write("layout_counts", layouts)
    out = []
    for seed in range(100, 100 + opts.repeats):
        for mode in MODES:
            out.append(simulate(data, vector, g, seed, fixed, mode))
    samples = write("monte_carlo", out)
    means = samples.groupby("mode").mean(numeric_only=True)
    means["rel_rms"] = samples.groupby("mode").relative.agg(
        lambda x: np.sqrt(np.mean(x**2))
    )
    means["relative_std"] = samples.groupby("mode").relative.std()
    means["nll_rms"] = samples.groupby("mode").nll.agg(
        lambda x: np.sqrt(np.mean((x - loss) ** 2))
    )
    means.to_csv(OUT / "summary.csv")
    # Check the structural assumption of the prefix calculation for the full
    # planned schedule, independently of the random CDF rounding outcome.
    n = data.sizes
    visits = (4 * fixed * n + n.sum() - 1) // n.sum()
    if (visits * np.minimum(n, 6) > n).any():
        raise ValueError("Insufficient distinct records for exchangeable draws")
    write(
        "prefix",
        prefix_noise(fixed, exact.iloc[0].rel_rms, means.loc["balanced", "rel_rms"]),
    )
    print(means.round(6).to_string(), flush=True)
    meta = dict(
        sampler=coverage.digest(sampling.__file__),
        audit=coverage.digest(__file__),
        coverage=coverage.digest(coverage.__file__),
        scores=hashes,
        steps=fixed,
        records=coverage.p4.manifest()["coverage"]["train"]["rows_sha256"],
        repeats=opts.repeats,
        first=100,
        full_nll=loss,
        full_grad_norm=np.linalg.norm(g),
    )
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
