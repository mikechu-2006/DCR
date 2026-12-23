"""CPU preview of strict [2,4) warmup, without reading held-out scores or training."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_plan as proposal, cnn_sv35_lambda_train as lam


def fresh_groups(rows, table, pol, seed):
    """Independent λ=1 proposal stream. Do not borrow the baseline's later draws."""
    folds = rows.fold.to_numpy()
    chart = rows.chart.to_numpy()
    pools = proposal.lam.cells(rows)
    n = rows.groupby("player_id", sort=False).size().to_numpy()
    start = np.cumsum(n) - n
    start, n = start[n > 1], n[n > 1]
    cdf = np.cumsum(n)
    rng = np.random.default_rng([20261221, 24, seed])
    while True:
        h = np.searchsorted(cdf, rng.integers(cdf[-1]), side="right")
        initial = start[h] + rng.choice(n[h], min(6, n[h]), replace=False)
        yield proposal.draw(initial, rng, folds, chart, pools, table, pol)[0]


def sampled_pairs(groups, rows, scores, shuffle_seed=None):
    rng = (
        np.random.default_rng([20261221, 240, shuffle_seed])
        if shuffle_seed is not None
        else None
    )
    d = rows.beatmap_id.map(scores).to_numpy()
    assert np.isfinite(d).all()
    ids = rows.beatmap_id.to_numpy()
    loss = rows.loss.to_numpy()
    for group in groups:
        i, j = proposal.base.TRI[len(group)]
        gap = np.abs(d[group[i]] - d[group[j]])
        keep = np.flatnonzero((gap >= 2) & (gap < 4))
        # Permute chart positions within the same player-period group, keeping
        # the selected edge pattern. Recompute every label after permutation.
        if rng is not None and len(keep):
            group = rng.permutation(group)
        for k in keep:
            a, b = group[i[k]], group[j[k]]
            yield ids[a], ids[b], 0.5 + 0.5 * np.sign(loss[b] - loss[a]), 0.25 / len(i)


def refill(counts, pairs):
    """Pack retained pairs, carrying any surplus into the next step."""
    for n in counts:
        index, a, b, y, w = {}, [], [], [], []
        for _ in range(n):
            i, j, label, weight = next(pairs)
            a.append(index.setdefault(i, len(index)))
            b.append(index.setdefault(j, len(index)))
            y.append(label)
            w.append(weight)
        yield list(index), np.array(a), np.array(b), np.array(y), np.array(w) / sum(w)


def measure(draws, scores, frames, restrict=False):
    seen = set()
    steps = empty = pairs = forward = backward = charts = 0
    mass = reverse = 0.0
    limit = lam.job.rf.MAX_FRAMES
    for ids, i, j, y, w in draws:
        steps += 1
        d = np.array([scores[t] for t in ids])
        delta = d[j] - d[i]
        sel = (
            (abs(delta) >= 2) & (abs(delta) < 4) if restrict else np.ones(len(y), bool)
        )
        if not sel.any():
            empty += 1
            continue
        pairs += sel.sum()
        mass += w[sel].sum(dtype=float)
        reverse += w[sel & (delta * (2 * y - 1) < 0)].sum(dtype=float)
        active = [ids[t] for t in np.union1d(i[sel], j[sel])]
        seen.update(active)
        charts += len(active)
        blocks = [
            (len(g), max(frames[t] for t in g))
            for g in lam.train.groups(active, frames, limit)
        ]
        padded = sum(n * ((f + 19) // 20) * 20 for n, f in blocks)
        replay = sum(n * f for n, f in blocks) > 1.5 * limit
        backward += padded
        forward += padded * (1 + replay)
    return dict(
        pairs=pairs,
        mass_pct=100 * mass / steps,
        empty=empty,
        unique=len(seen),
        reverse_pct=100 * reverse / mass,
        charts=charts,
        forward=forward,
        backward=backward,
    )


def main():
    _, rows, _, _, _, table, pol, scores = proposal.inputs()
    frames = proposal.p4.ChartCache().frames
    results = []
    for seed in range(3):
        ref, draws = lam.checked_plan("L1", seed)
        warm = draws[: ref["steps"][0]]
        base = measure(warm, scores, frames)
        cut = measure(warm, scores, frames, True)
        groups = fresh_groups(rows, table, pol, seed)
        stream = sampled_pairs(groups, rows, scores)
        full = list(refill([len(row[3]) for row in warm], stream))
        band = measure(full, scores, frames, True)
        assert band["pairs"] == base["pairs"] and np.isclose(band["mass_pct"], 100)
        random_stream = sampled_pairs(
            fresh_groups(rows, table, pol, seed), rows, scores, seed
        )
        control = list(refill([len(row[3]) for row in warm], random_stream))
        assert len(full) == len(control) == len(warm)
        for x, y in zip(full, control, strict=True):
            np.testing.assert_array_equal(x[4], y[4])
        matched = measure(control, scores, frames)
        for name, stats in (
            ("original", base),
            ("mask", cut),
            ("refill", band),
            ("matched", matched),
        ):
            results.append(
                dict(
                    seed=seed,
                    arm=name,
                    **stats,
                    forward_ratio=stats["forward"] / base["forward"],
                    backward_ratio=stats["backward"] / base["backward"],
                )
            )
    df = pd.DataFrame(results)
    print(df.round(4).to_string(index=False))
    print(df.drop(columns="seed").groupby("arm").mean().round(4).to_string())


if __name__ == "__main__":
    main()
