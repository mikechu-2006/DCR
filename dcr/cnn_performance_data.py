"""Attach per-play observations to the locked P4 CNN pair sampling schedule."""
from __future__ import annotations

import numpy as np


def sample_plan(records, seed, budget=300000):
    """Return the original BT plan and aligned (row_index, gap, group, group_size).

    Each row_index addresses this step's unique chart list. The same chart can
    occur in several draws with different gap = 1 - ACC. A repeated player
    segment still contributes separate draws. The stopping budget counts pairs.
    """
    train = records.loc[records.split == "train"].sort_values(["player_id", "beatmap_id"])
    keys = ["player_id", "beatmap_id"]
    if train[keys].isna().any().any() or train.duplicated(keys).any():
        raise ValueError("Expected unique, non-null player segment and chart pairs")
    sizes = train.groupby("player_id").size().to_numpy()
    offsets = np.cumsum(sizes) - sizes
    offsets, sizes = offsets[sizes > 1], sizes[sizes > 1]
    if not len(sizes):
        raise ValueError("No comparable training segments")
    charts = train.beatmap_id.to_numpy(dtype=np.int64)
    losses = train.loss.to_numpy(dtype=np.float64)
    gaps = np.exp(losses).astype(np.float32)
    if not ((gaps > 0) & (gaps < 1)).all():
        raise ValueError("Training loss must encode a finite ACC strictly between zero and one")

    # Preserve cnn_history_data.sample_plan's RNG calls, pair order and dtypes.
    prob = sizes.astype(np.float64)
    prob /= prob.sum()
    pairs = {k: np.triu_indices(k, 1) for k in range(2, 7)}
    rng = np.random.default_rng(seed)
    plan, extra, views = [], [], 0
    while views < budget:
        positions, observations, pair_rows, weights = {}, [], [], []
        for idx in rng.choice(len(sizes), size=4, replace=True, p=prob):
            k = min(6, int(sizes[idx]))
            rows = offsets[idx] + rng.choice(int(sizes[idx]), size=k, replace=False)
            ci = np.array([positions.setdefault(int(c), len(positions)) for c in charts[rows]])
            observations.append((ci, rows))
            i, j = pairs[k]
            pair_rows.append((ci[i], ci[j], rows[i], rows[j]))
            weights.extend([0.25 / len(i)] * len(i))
        ia, ib, a, b = (np.concatenate(v) for v in zip(*pair_rows))
        y = np.where(losses[a] < losses[b], 1., np.where(losses[a] > losses[b], 0., 0.5))
        plan.append((list(positions), ia, ib, y.astype(np.float32), np.array(weights, np.float32)))

        row_index, selected = (np.concatenate(v) for v in zip(*observations))
        group_size = np.array([len(rows) for _, rows in observations], dtype=np.int64)
        group = np.repeat(np.arange(len(observations), dtype=np.int64), group_size)
        extra.append((row_index, gaps[selected], group, group_size))
        views += len(y)
    return plan, extra
