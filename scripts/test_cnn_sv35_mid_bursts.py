"""Synthetic checks for reversal timing and repeated best records."""

import numpy as np
import pandas as pd
import pytest

from scripts import cnn_sv35_mid_bursts as b


def test_reject_other_partitions():
    for part in (None, "test", "all"):
        with pytest.raises(ValueError):
            b.load(part)


def test_window_and_segment_permutation():
    t = np.array([7, 0, 1, 15]) * b.DAY
    counts = np.array([5, 8, 1, 2])
    assert b.window(t, counts[None, :], 7).tolist() == [9]
    assert b.window(t, (counts > 0)[None, :], 7).tolist() == [2]
    draws = b.reassign(counts, np.array([0, 0, 1, 1]), 100, np.random.default_rng(0))
    assert (np.sort(draws[:, :2]) == [5, 8]).all()
    assert (np.sort(draws[:, 2:]) == [1, 2]).all()


def test_shared_easy_record_and_opportunities():
    rows = pd.DataFrame(
        dict(
            beatmap_id=np.arange(5),
            player_seg=0,
            score=[0, 0, 0, 3, 3],
            loss=np.log1p(-np.array([0.91, 0.98, 0.999, 0.97, 0.97])),
            time_s=np.array([0, 60, 50, 40, 41]) * b.DAY,
        )
    )
    z = pd.DataFrame(dict(easy=[0, 0, 1, 1, 2], hard=[3, 4, 3, 4, 3], rev=[1, 1, 0, 0, 0], gap=3.1, w=1.0))
    obs, ref = b.account(rows, z, 100, np.random.default_rng(3))
    assert (obs["pairs7d"], obs["distinct7d"], obs["eligible_records"]) == (2, 1, 2)
    assert np.all(ref["pairs7d_matched"] == 2)
    assert np.all(ref["easy1_lag"] == 2)
    assert set(ref["easy1"]) == {1, 2}
    timing = b.chronology(rows, z)
    assert timing["same_hard"]["later30_control"] == 0
    assert timing["same_hard"]["later30"] == 1
    assert timing["same_easy"]["n"] == 0
    assert timing["eligible_bins"] == [0, 2, 0, 0, 2]


def test_period_recovery_does_not_cross_accounts():
    from scripts import cnn_sv35_mid_periods as periods

    rows = pd.DataFrame(
        dict(
            player_id=[1, 1, 9, 9, 2, 2],
            beatmap_id=np.arange(6),
            player_id_base=[1, 1, 1, 1, 2, 2],
            player_seg=[0, 0, 1, 1, 0, 0],
            loss=np.log1p(-np.array([0.92, 0.97, 0.998, 0.997, 0.93, 0.98])),
        )
    )
    mid = pd.DataFrame(dict(easy=[4], hard=[5], rev=[1], w=[2]))
    far = pd.DataFrame(dict(easy=[0], hard=[1], rev=[1], w=[2]))
    table = periods.period_table(rows, mid, far)
    result = periods.comparison(table, table.index == 1)
    assert result["recovered"]["records"] == 2
    assert result["recovered"]["pairs"] == 0
    assert result["remove_periods"]["mid"]["reversals"] == 1
    assert result["remove_periods"]["far"]["reversals"] == 0


def test_progression_ignores_reversed_endpoints():
    from scripts import cnn_sv35_mid_periods as periods

    rows = pd.DataFrame(
        dict(
            player_id=1,
            score=[0, 3, 0, 0.1, 0.2],
            time_s=np.array([0, 90, 0, 60, 120]) * b.DAY,
            n_plays=[2, 2, 2, 2, 3],
            loss=np.log1p(-np.array([0.92, 0.97, 0.95, 0.96, 0.91])),
        )
    )
    mid = pd.DataFrame(dict(easy=[0], hard=[1], rev=[1]))
    stats = periods.progression(rows, mid, mid.iloc[:0])
    assert stats["size"].tolist() == [1, 1]
    np.testing.assert_allclose(stats.change, 1)
