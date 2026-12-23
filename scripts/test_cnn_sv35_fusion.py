"""Sanity checks for nonnegative full-pair BT fusion."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.special import expit

from scripts.cnn_sv35_fusion import fit


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.a = np.array([0.0, 1.0, 0.0])
        self.b = np.array([0.0, 0.0, 1.0])
        self.ds = SimpleNamespace(
            split="val",
            ia=np.zeros(2, dtype=int),
            ib=np.array([1, 2]),
            y=expit([0.6, 1.2]),
            weight=np.array([1.0, 3.0]),
        )

    def test_exact_slopes_and_scaling(self):
        slope, nll = fit(self.ds, [self.a, self.b])
        np.testing.assert_allclose(slope, [0.6, 1.2], atol=1e-6)
        other, alt = fit(self.ds, [self.a * 2, self.b * 3])
        np.testing.assert_allclose(other, [0.3, 0.4], atol=1e-6)
        self.assertAlmostEqual(nll, alt)

    def test_unhelpful_branch(self):
        slope, nll = fit(self.ds, [self.a, -self.b])
        np.testing.assert_allclose(slope, [0.6, 0], atol=1e-6)
        self.assertAlmostEqual(nll, fit(self.ds, [self.a])[1])

    def test_test_fit_requires_opt_in(self):
        self.ds.split = "test"
        with self.assertRaises(ValueError):
            fit(self.ds, [self.a])
        opt, _ = fit(self.ds, [self.a], optimistic=True)
        np.testing.assert_allclose(opt, [0.6], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
