"""Safety properties of the frozen-score regularized probability link."""
import unittest

import numpy as np

from scripts import cnn_sv35_du_saturation as model
from scripts.cnn_sv35_du_connectivity import chart_groups
from scripts.test_cnn_sv35_du_summary import synthetic


class BoundedLinkTests(unittest.TestCase):
    def setUp(self):
        self.d = np.array([-6., -1., -.1, 0., .2, .5, 2., 8.])
        self.y = (self.d > 0).astype(float)
        self.w = np.arange(1., 9.)

    def test_separable_scores_stay_fixed_and_logit_bounded(self):
        diff = self.d.copy()
        diff.flags.writeable = False
        beta = 1.7
        a, b = model.fit(diff, self.y, self.w, beta=beta, penalty=.01)
        np.testing.assert_array_equal(diff, self.d)
        self.assertTrue(.5 <= a / beta <= 2.)
        self.assertTrue(-1e-12 <= (b - a/8) / beta <= 1. + 1e-12)
        gaps = np.r_[-1e9, diff, 1e9]
        logits = model.saturate(gaps, a, b)
        self.assertTrue((np.diff(logits) > 0).all())
        self.assertLessEqual(np.abs(logits).max(), 8.)
        np.testing.assert_array_equal(np.sign(logits), np.sign(gaps))
        np.testing.assert_allclose(logits, -model.saturate(-gaps, a, b))

    def test_change_of_score_units_and_weight_units(self):
        p = model.fit(self.d, self.y, self.w, beta=1., penalty=.1)
        q = model.fit(4*self.d, self.y, 2*self.w, beta=.25, penalty=.1)
        np.testing.assert_allclose(model.saturate(self.d, *p), model.saturate(4*self.d, *q),
                                   atol=1e-10, rtol=0.)

    def test_chart_groups_allow_ties_and_indirect_cycles(self):
        # 0→1→2→0, 2↔3, 4→0 and 1→5. Chart 6 never appears.
        groups = chart_groups(7, np.array([0, 1, 0, 2, 4, 5]), np.array([1, 2, 2, 3, 0, 1]),
                              np.array([1., 1., 0., .5, 1., 0.]))
        for key, ids in (("core", [0, 1, 2, 3]), ("only_easier", [4]),
                         ("only_harder", [5]), ("isolated", [6]), ("other", [])):
            self.assertEqual(np.flatnonzero(groups[key]).tolist(), ids)

    def test_invalid_hyperparameters(self):
        for beta, penalty in [(0., .01), (np.inf, .01), (1., -.1), (1., np.nan)]:
            with self.assertRaises(ValueError):
                model.fit(self.d, self.y, self.w, beta=beta, penalty=penalty)

    def test_fold_excludes_both_endpoints_and_preserves_prior(self):
        cv, raw, _ = synthetic()
        ds = cv.val
        raw.flags.writeable = False
        _, _, before = model.estimate(cv, raw, "family", .01)
        _, _, prior = model.estimate(cv, raw, "family", fixed=True)
        self.assertTrue(all(beta == a and b == a/8 for beta, a, b in prior))
        _, _, ev = cv.folds["family"][1]
        held = np.unique(np.r_[ds.ia[ev], ds.ib[ev]])
        touches = np.isin(ds.ia, held) | np.isin(ds.ib, held)
        ds.y[touches] = 1 - ds.y[touches]
        _, _, after = model.estimate(cv, raw, "family", .01)
        self.assertEqual(before[1], after[1])


if __name__ == "__main__":
    unittest.main()
