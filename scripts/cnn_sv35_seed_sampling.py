"""Balanced record sampling for P4. The plan builder only requires NumPy + pandas."""

from __future__ import annotations


import numpy as np

LAYOUTS = ((4, 6), (6, 4), (8, 3), (12, 2), (3, 8), (2, 12))


def _rows(rows):
    if (
        not rows.split.eq("train").all()
        or rows.duplicated(["player_id", "beatmap_id"]).any()
    ):
        raise ValueError("Expected only unique training period/chart rows")
    table = rows.sort_values(["player_id", "beatmap_id"])
    table = table[table.groupby("player_id").player_id.transform("size") > 1]
    sizes = table.groupby("player_id").size().to_numpy(np.int64)
    if not len(sizes) or not np.isfinite(table.loss).all():
        raise ValueError("No valid comparable records")
    return sizes, table.beatmap_id.to_numpy(np.int64), table.loss.to_numpy(np.float64)


def systematic(sizes, draws, rng):
    """Randomly permuted CDF, single common offset, global shuffle. Integer arithmetic."""
    n = int(sizes.sum())
    order = rng.permutation(len(sizes))
    cdf = np.cumsum(sizes[order]) * draws
    points = rng.integers(n) + np.arange(draws, dtype=np.int64) * n
    counts = order[np.searchsorted(cdf, points, side="right")]
    rng.shuffle(counts)
    return counts


def _rotate(n, k, tail, rng):
    """Take the next k distinct records. Finish the current cycle before reusing any."""
    if len(tail) >= k:
        return tail[:k], tail[k:]
    new = rng.permutation(n)
    if not len(tail):
        return new[:k], new[k:]
    # Prefix the new cycle with records not already used in this draw. The excluded
    # records remain available in the rest of the new cycle.
    allowed = np.ones(n, dtype=bool)
    allowed[tail] = False
    take = new[allowed[new]][: k - len(tail)]
    keep = np.ones(n, dtype=bool)
    keep[take] = False
    return np.concatenate([tail, take]), new[keep[new]]


def draws(sizes, seed, steps, *, groups=4, cap=6, balance=True, rotate=True):
    if steps < 1 or groups < 1 or cap < 2:
        raise ValueError("Need positive steps, groups and at least two records")
    # Separate streams from each other and from the original warm-up sequence.
    g, r = (
        np.random.default_rng(x)
        for x in np.random.SeedSequence([seed, 20261217]).spawn(2)
    )
    count = steps * groups
    periods = (
        systematic(sizes, count, g)
        if balance
        else g.choice(len(sizes), count, p=sizes / sizes.sum())
    )
    starts = np.cumsum(sizes) - sizes
    tails = {}
    empty = np.empty(0, dtype=np.int64)
    for row in periods.reshape(steps, groups):
        records = []
        for p in row:
            n = int(sizes[p])
            k = min(n, cap)
            if rotate:
                ids, tails[p] = _rotate(n, k, tails.get(p, empty), r)
            else:
                ids = r.choice(n, k, replace=False)
            records.append(ids + starts[p])
        yield row, records


def _batch(charts, loss, records, triangles):
    positions = {}
    parts = []
    for r in records:
        ci = np.array([positions.setdefault(int(b), len(positions)) for b in charts[r]])
        i, j = triangles[len(r)]
        parts.append(
            (
                ci[i],
                ci[j],
                r[i],
                r[j],
                np.full(len(i), 1 / (len(records) * len(i)), dtype=np.float32),
            )
        )
    ia, ib, a, b, w = (np.concatenate(x) for x in zip(*parts))
    y = ((np.sign(loss[b] - loss[a]) + 1) / 2).astype(np.float32)
    return (list(positions), ia, ib, y, w), a, b


def balanced_plan(rows, seed, steps):
    """Return a native H60 plan with exactly 'steps' batches of four player-periods."""
    sizes, charts, loss = _rows(rows)
    triangles = {k: np.triu_indices(k, 1) for k in range(2, 7)}
    return [
        _batch(charts, loss, records, triangles)[0]
        for _, records in draws(sizes, seed, steps)
    ]
