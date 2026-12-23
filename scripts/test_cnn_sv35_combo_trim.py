"""Direct tests of order, double-high masking and standardization."""

import numpy as np
import pandas as pd
import pytest
from scripts import cnn_sv35_combo_trim as audit


def test_combination_before_trimming():
    # 1. A low-ranked easy endpoint triggers hard exclusion even if trimming would erase it.
    # 2. The only far pair is double-high.
    # 3. 5.9 is below the hard cut, but the exponential score is high.
    acc = [0.93] + [0.98] * 6 + [0.997, 0.999, 0.94, 0.97]
    rows = pd.DataFrame(
        dict(
            player_id=[1] * 7 + [2] * 2 + [3] * 2,
            beatmap_id=np.arange(11),
            n_plays=2,
            score=[0, 1, 2, 3, 4, 5, 6, 0, 7, 0, 5.9],
            loss=np.log1p(-np.array(acc)),
        )
    )
    _, i, j, masks, counts = audit.choose(rows)
    assert len(i) == 22 and len(j) == 22
    assert counts == {"hard": 1, "combo": 2}
    assert np.flatnonzero(masks["combo15"]).tolist() == [7, 8]
    assert np.flatnonzero(~masks["only15"]).tolist() == [0]


def test_fixed_gap_composition():
    x = audit.standardize(np.array([[4, 6], [2, 0]]), np.array([[3, 1], [1.5, 0]]))
    assert x["coverage"] == 1 and x["initial"] == pytest.approx(0.2)
    assert x["adjusted"] == pytest.approx(0.2)
