"""Exact train-only mass of gap-weighted targets and group proposals on A995.

Run from DCR root with python -B scripts/cnn_sv35_gap_preview.py.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_curve_gaps as gaps  # noqa: E402


def preferences(g):
    far = 0.25 + 0.75 / (1 + (g / 3) ** 4)
    both = np.maximum(0.25, far * (1 - 0.6 * np.exp(-((g / 0.75) ** 2))))
    return np.ones_like(g), far, both


def expected_group(r, i, j, n):
    """Conditional expectation of mean preference given focal pair (i,j) selected."""
    k = min(6, n)
    if n <= k:
        return np.full_like(r, r.mean())
    # Each adjacent edge needs one more sampled record, each disjoint edge needs two.
    incident = np.bincount(i, weights=r, minlength=n) + np.bincount(j, weights=r, minlength=n)
    adjacent = incident[i] + incident[j] - 2 * r
    disjoint = r.sum() - adjacent - r
    return (r + adjacent * (k - 2) / (n - 2) + disjoint * ((k - 2) * (k - 3)) / ((n - 2) * (n - 3))) / (
        k * (k - 1) / 2
    )


def preview():
    rows = gaps.p4.load_records("train")
    ids, chart = np.unique(rows.beatmap_id.to_numpy(), return_inverse=True)
    models, _ = gaps.load(ids)
    d = np.mean([model[0] for model in models], axis=0)[chart]
    passed = rows.loss.to_numpy(float) <= np.log1p(-0.965)
    columns = ["total", "g<0.5", "g<1", "1<=g<3", "g>=3", "g>=6", "dan"]
    mass = np.zeros((3, 3, len(columns)))
    count = dan_count = 0
    for ix in rows.groupby("player_id", sort=False).indices.values():
        n = len(ix)
        if n < 2:
            continue
        i, j = np.triu_indices(n, 1)
        a, b = ix[i], ix[j]
        g = abs(d[a] - d[b])
        dan = passed[a] ^ passed[b]
        count += len(i)
        dan_count += int(dan.sum())
        masks = np.stack([np.ones_like(g, bool), g < 0.5, g < 1, (g >= 1) & (g < 3), g >= 3, g >= 6, dan])
        k = min(6, n)
        pairs = k * (k - 1) // 2
        for arm, r in enumerate(preferences(g)):
            accepted = expected_group(r, i, j, n)
            assert abs(accepted.sum() - r.sum()) < 1e-7
            # Group loss averages the edges. Raw occurrence counts also scale with group size.
            vals = np.stack([r, accepted, accepted * pairs])
            mass[:, arm] += 2 / (n - 1) * (vals @ masks.T)
    assert (count, dan_count) == (4920549, 1636054)
    np.testing.assert_allclose(mass[0, 0, 0], 249978)
    np.testing.assert_allclose(mass[0, :, 0], mass[1, :, 0])
    print("Acceptance probabilities", mass[0, :, 0] / mass[0, 0, 0])
    for mode, block in zip(("target", "accepted_group_uniform_edge", "accepted_raw_pair_count"), mass):
        print(mode, "(%)")
        print(
            pd.DataFrame(
                100 * block[:, 1:] / block[:, :1], columns=columns[1:], index=["base", "far", "both"]
            )
            .round(5)
            .to_string()
        )


if __name__ == "__main__":
    preview()
