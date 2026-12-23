"""Grid roots, derivative support, and 100 Hz receptive field geometry."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_history_coverage import GRID, describe, gradient, roots  # noqa: E402


class TestThresholdCoverage(unittest.TestCase):
    def test_support_and_clipping(self):
        t = np.array([0, 2, 120, 142, 259, 260, 699, 710])
        p = np.arange(1., 9.)
        for active in ([0], [0, 2], [0, 259], [2, 260], [0, 142, 699, 710]):
            g = np.isin(t, active).astype(float)
            values = describe(t, p, g/g.sum(), 1421)
            mask = np.zeros(1421, dtype=bool)
            for location in active:
                mask[max(0, 2*location-258):2*location+259] = True
            self.assertEqual(values["seconds"], mask.sum()/100)
            self.assertEqual(values["segments"], (np.diff(np.r_[0, mask]) == 1).sum())
            self.assertEqual(values["notes"], p[mask[2*t]].sum())

    def test_root_and_gradient(self):
        rng = np.random.default_rng(123)
        x, p = rng.normal(size=54), rng.integers(1, 5, 54).astype(float)
        direction = rng.normal(size=54)
        eps = 1e-6
        scores = roots(x, p)
        left, right = roots(x-eps*direction, p), roots(x+eps*direction, p)
        self.assertEqual(set(scores), set(GRID))
        for name, (power, a) in GRID.items():
            d = scores[name]
            self.assertAlmostEqual(np.average(np.maximum(0, x-d)**power, weights=p), a**power)
            grad = gradient(x, p, name, d)
            self.assertAlmostEqual(grad.sum(), 1.)
            self.assertAlmostEqual(grad @ direction, (right[name]-left[name])/(2*eps), places=6)
        self.assertGreater(scores["p2_0.1"], scores["p2_0.2"])


if __name__ == "__main__":
    unittest.main()
