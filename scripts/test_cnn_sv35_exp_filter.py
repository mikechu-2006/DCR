"""Synthetic checks of the two per-period filters and their disjoint-endpoint audit."""

import numpy as np
import pandas as pd
import pytest
from scripts import cnn_sv35_exp_filter as study


def example():
    return pd.DataFrame(
        dict(
            player_id=[8, 8, 8, 8, 2, 2, 2],
            beatmap_id=[2, 1, 3, 4, 6, 5, 7],
            score=[0, 1, 3, 7, 2, 2, 3],
            n_plays=[3, 2, 2, 5, 3, 4, 5],
            loss=np.log1p(-np.array([0.91, 0.95, 0.97, 0.98, 0.997, 0.998, 0.999])),
        )
    )


def test_period_scores_and_disjoint_endpoints():
    rows = example()
    seg, _, n, plays, total, incident, peak = study.period_scores(rows)
    np.testing.assert_array_equal(n, [4, 3])
    np.testing.assert_array_equal(plays, [12, 12])
    np.testing.assert_allclose(total, [np.exp([1, 3, 7, 2, 6, 4]).sum(), 0])
    z = pd.DataFrame(dict(easy=[1, 0], hard=[3, 2], rev=[1, 1], gap=[6, 3]))
    held = study.loo(rows, z, seg, plays, total, incident)
    np.testing.assert_allclose(held, [np.exp(3) / 5, np.exp(6) / 7])
    assert peak[0] == pytest.approx(incident[3])
    assert study.trim_order(rows).tolist() == [0, 1, 2, 3, 1, 0, 2]


def test_one_dominant_and_residual_threshold():
    rows = example()
    seg, _, _, plays, total, incident, peak = study.period_scores(rows)
    keep, saved = study.targeted(rows, seg, plays, total, incident, peak, 10)
    assert saved == 1 and np.flatnonzero(~keep).tolist() == [3]
    inventory, w = study.inventory(rows, seg, keep)
    assert inventory["pairs"] == 3 and inventory["dan"] == 2
    assert w[0] == pytest.approx(1)
    keep, saved = study.targeted(rows, seg, plays, total, incident, peak, 1)
    assert saved == 0 and keep.tolist() == [False] * 4 + [True] * 3


def test_base_five_and_boundary():
    rows = example()
    seg, _, _, plays, total, incident, _ = study.period_scores(rows, 5.0)
    assert total[0] == sum(5**k for k in [1, 3, 7, 2, 6, 4])
    z = pd.DataFrame(dict(easy=[1], hard=[3], rev=[1], gap=[6]))
    assert study.loo(rows, z, seg, plays, total, incident, 5.0)[0] == pytest.approx(125 / 5)
    assert 5**6 / 520 > 30 > 5**6 / 521
