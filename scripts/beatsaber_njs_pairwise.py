"""Paired validation package intervals with fixed OOF links for the NJS stems."""

import numpy as np
from scipy.special import expit

from dcr.beatsaber_pairs import _fit


def compare(
    val,
    candidate,
    baseline,
    candidate_metrics,
    baseline_metrics,
    *,
    draws=2000,
    seed=20261227
):
    """Candidate minus original, using the same weight and fold rules as Pairs.evaluate."""
    if val.split != "val":
        raise ValueError("Only validation predictions may be compared")
    n = len(val.boards)
    packages, group = np.unique(val.families, return_inverse=True)
    m = len(packages)
    sizes = np.diff(val.offsets)
    pairs = []
    for size in np.unique(sizes):
        start = val.offsets[:-1][sizes == size, None]
        left, right = np.triu_indices(size, 1)
        i, j = (start + left).ravel(), (start + right).ravel()
        pairs.append(
            (
                val.index[i] * n + val.index[j],
                (1 + np.sign(val.acc[i] - val.acc[j])) / 2,
                np.full(len(i), 2 / (size - 1)),
            )
        )
    codes, labels, weight = (np.concatenate(col) for col in zip(*pairs))
    key, inv = np.unique(codes, return_inverse=True)
    a, b = divmod(key, n)
    w = np.bincount(inv, weights=weight)
    y = np.bincount(inv, weights=weight * labels) / w
    fold = (np.random.default_rng(20261217).permutation(m) % 5)[group]
    low, high = np.minimum(fold[a], fold[b]), np.maximum(fold[a], fold[b])

    def contributions(vectors, expected):
        d, u = vectors
        direction = (1 + np.sign(d[b] - d[a])) / 2
        acc = np.bincount(inv, weights=weight * (direction[inv] == labels)) / w
        x = (d[b] - d[a]) / np.sqrt((np.exp(2 * u[a]) + np.exp(2 * u[b])) / 2)
        loss = np.full(len(x), np.nan)
        for code in np.unique(5 * low + high):
            l, r = divmod(code, 5)
            keep = (low != l) & (low != r) & (high != l) & (high != r)
            take = (low == l) & (high == r)
            beta, eps = _fit(x[keep], y[keep], w[keep])
            z = beta * x[take]
            p = eps + (1 - 2 * eps) * expit(z)
            q = eps + (1 - 2 * eps) * expit(-z)
            loss[take] = -y[take] * np.log(p) - (1 - y[take]) * np.log(q)
        if not np.allclose(
            [np.average(acc, weights=w), np.average(loss, weights=w)],
            [expected["acc_record"], expected["nll"]],
            atol=1e-10,
            rtol=0,
        ):
            raise ValueError("Paired contributions differ from the validation report")
        return np.array([100 * acc, loss])

    delta = contributions(candidate, candidate_metrics) - contributions(
        baseline, baseline_metrics
    )
    # Keep calibrated predictions, players and original pair weights fixed.
    cnt = (
        np.random.default_rng(seed)
        .multinomial(m, np.full(m, 1 / m), size=draws)
        .astype(float)
    )
    cells = group[a] * m + group[b]

    def weighted(obs):
        mat = np.bincount(cells, weights=obs, minlength=m * m).reshape(m, m)
        # Two endpoints from a shared package get one multiplicity, not its square.
        return (cnt * (cnt @ mat)).sum(axis=1) - (cnt * (cnt - 1)) @ np.diag(mat)

    den = weighted(w)
    if (den <= 0).any():
        raise ValueError("Empty validation package draw")
    result = dict(families=m, draws=draws, seed=seed)
    for name, diff in zip(("acc_pp", "nll"), delta):
        result[name] = dict(
            point=float(np.average(diff, weights=w)),
            range95=np.quantile(weighted(w * diff) / den, [0.025, 0.975]).tolist(),
        )
    return result
