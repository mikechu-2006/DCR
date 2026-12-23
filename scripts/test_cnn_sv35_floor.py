"""Compare the closed-form floor counts with explicit enumeration."""

from itertools import combinations
import numpy as np
import pandas as pd
import pytest
from scripts import cnn_sv35_floor as study


@pytest.mark.parametrize("mode", ["a995", "high", "paired", "hybrid"])
@pytest.mark.parametrize("threshold", [90, 95, 96.5, 98])
def test_pair_masks(mode, threshold):
    acc = [0.87, 0.9, 0.92, 0.95, 0.965, 0.971, 0.981, 0.995, 0.996, 0.998, 0.99, 0.992, 0.94]
    rows = pd.DataFrame(
        dict(
            beatmap_id=np.arange(len(acc)),
            player_id_base=[1] * 10 + [2] * 3,
            player_seg=0,
            loss=np.log1p(-np.asarray(acc)),
        )
    )
    d = {i: 6 * i for i in range(len(rows))}
    pairs = study.far_pairs(rows, d)
    report, subset = study.rule(rows, pairs, mode, threshold)
    labels = []
    for group in (range(10), range(10, 13)):
        active = [
            idx
            for idx in group
            if (mode == "paired" or acc[idx] > (0.90 if mode == "hybrid" else threshold / 100))
            and (mode != "a995" or acc[idx] <= 0.995)
        ]
        for i, j in combinations(active, 2):
            if min(acc[i], acc[j]) > 0.995 or max(acc[i], acc[j]) <= threshold / 100:
                continue
            weight = 2 / (len(active) - 1)
            k = min(len(active), 6)
            labels.append(
                (
                    i,
                    j,
                    weight,
                    weight * k * (k - 1) / 2,
                    acc[i] < acc[j],
                    (acc[i] >= 0.965) != (acc[j] >= 0.965),
                )
            )
    a, b, w, r, rev, dan = map(np.array, zip(*labels))
    assert set(zip(a, b)) == set(zip(subset.easy, subset.hard))
    assert report["pairs"] == len(labels)
    assert report["dan"] == sum(dan)
    assert report["far"]["rate"] == pytest.approx(np.average(rev, weights=w))
    assert report["per10k_draws"] == pytest.approx(np.average(rev, weights=r) * 1e4)


def test_exclusion_frozen_before_changing_floor():
    from scripts.cnn_sv35_floor_exclude17 import exclude

    # The first account reverses only at the original floor, across one of its two windows.
    # The second reverses solely when a low record is restored. The third has a tie.
    rows = pd.DataFrame(
        dict(
            player_id_base=[1, 1, 1, 1, 2, 2, 3, 3],
            player_seg=[0, 0, 1, 1, 0, 0, 0, 0],
            beatmap_id=[1, 2] * 4,
            loss=np.log1p(-np.array([0.91, 0.94, 0.98, 0.97, 0.85, 0.96, 0.94, 0.94])),
        )
    )
    scores = {1: 0.0, 2: 6.0}
    kept, ids, _ = exclude(rows, scores)
    assert ids == {1}
    assert kept.player_id_base.tolist() == [2, 2, 3, 3]
    pairs = study.far_pairs(kept, scores)
    assert study.rule(kept, pairs, "a995", 92)[0]["far"]["reversals"] == 0
    assert study.rule(kept, pairs, "paired", 92)[0]["far"]["reversals"] == 1
