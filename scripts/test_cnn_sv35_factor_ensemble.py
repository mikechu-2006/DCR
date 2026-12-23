"""Ensemble aggregation happens before the pairwise link and fold calibration."""

from unittest.mock import patch

import numpy as np
import pytest

from scripts import cnn_sv35_factor_ensemble as ens
from scripts.test_cnn_sv35_factor_eval import panel


def test_requires_all_three_seeds():
    for idx in [(0, 1), (1, 2, 3), (0, 1, 2, 3)]:
        with pytest.raises(ValueError):
            ens.ensemble(dict.fromkeys(idx), None, None)


def test_raw_score_and_log_scale_mean_before_crossfit():
    ds, families, d, u, _ = panel()
    folds = list(ens.ev.link.cv.make_folds(ds, families, "family"))
    pairs = [(d - 0.4, u * 2), (d * 2, -u), (d * 0.5, u + 0.3)]
    entries = {s: s for s in (2, 0, 1)}
    with patch.object(ens.ev, "read_scores", lambda idx, *_: pairs[idx]):
        md, mu = ens.ensemble(entries, ds, None)
    np.testing.assert_allclose(md, (3.5 * d - 0.4) / 3)
    np.testing.assert_allclose(mu, (2 * u + 0.3) / 3)
    mixed = ens.ev.crossfit(ds, folds, md, mu)[0]["bt"]
    single = np.mean([ens.ev.crossfit(ds, folds, *p)[0]["bt"] for p in pairs], axis=0)
    assert not np.allclose(mixed, single)
