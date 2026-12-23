"""Synthetic checks for the validation-only HA50 probability links."""
import unittest

import numpy as np
from scipy.special import expit

from scripts import cnn_sv35_ha50_mixture as model
from scripts.test_cnn_sv35_du_summary import synthetic


class MixtureTest(unittest.TestCase):
    def test_likelihood_gradient_and_symmetry(self):
        gap = np.array([0., .1, .5, 2., 6., 50.])
        y = np.array([1., 1., .5, 0., 1., 0.])
        w = np.arange(1., 7.)/21
        for arm, spec in model.SPEC.items():
            theta = np.array(spec["start"])
            p, _ = model.reverse(arm, gap, theta)
            self.assertTrue(np.all(np.diff(p) < 0))
            self.assertEqual(p[0], .5)
            np.testing.assert_allclose(model.reverse(arm, -gap, theta)[0], 1-p)
            args = (arm, gap, y, w)
            _, grad = model.objective(theta, *args)
            for i, delta in enumerate(1e-6*np.eye(len(theta))):
                fd = (model.objective(theta+delta, *args)[0] -
                      model.objective(theta-delta, *args)[0]) / 2e-6
                self.assertAlmostEqual(grad[i], fd, places=6)
            prior = np.array(spec["center"])
            np.testing.assert_allclose(model.reverse(arm, gap, prior)[0], expit(-gap))

    def test_validation_only_and_held_out_fold(self):
        cv, d, _ = synthetic()
        d.flags.writeable = False
        losses, before = model.compare(cv, d)
        self.assertEqual(set(losses), {"bt", "sat", "noise", "mix"})
        ds = cv.val
        _, _, ev = cv.folds["family"][1]
        touched = np.unique(np.r_[ds.ia[ev], ds.ib[ev]])
        ds.y[np.isin(ds.ia, touched) | np.isin(ds.ib, touched)] = .5
        _, after = model.compare(cv, d)
        self.assertEqual(before[1], after[1])
        ds.split = "train"
        with self.assertRaises(ValueError):
            model.compare(cv, d)


if __name__ == "__main__":
    unittest.main()
