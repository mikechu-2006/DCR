"""Numerical tests for SV35 warm-to-final seed variation diagnostics."""

from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from scripts import cnn_sv35_seed_variation as v


class VariationTests(unittest.TestCase):
    def test_scale_only_seed_changes(self):
        latent = np.array([0.7, -1.4, 0.1])
        scores = (
            latent * np.array([1.0, 5.0, 2.0])[:, None]
            + np.array([0.0, -8.0, 4.0])[:, None]
        )
        d = np.diff(scores)
        z, details = v.normalize(d, [1.0, 2.0])
        np.testing.assert_allclose(v.residual(z), 0.0, atol=1e-14)
        self.assertAlmostEqual(details["scale_variance"], details["raw_variance"])
        self.assertAlmostEqual(details["shape_variance"], 0.0)

    def test_pure_disagreement_at_equal_size(self):
        d = np.array([[1.0, -3.0], [-1.0, 3.0], [1.0, -3.0]])
        z, details = v.normalize(d, [2.0, 1.0])
        self.assertAlmostEqual(details["shape_variance"], details["raw_variance"])
        amp, cancel = v.gap_parts(z)
        np.testing.assert_allclose(amp, 0.0, atol=1e-14)
        self.assertTrue(np.all(cancel > 0.0))

    def test_exact_gap_for_all_labels(self):
        z = np.array([[1.0, 0.0, -1.0], [2.0, 1.0, 1.0], [3.0, -2.0, -5.0]])
        amp, cancel = v.gap_parts(z)
        self.assertGreater(amp[0], 0.0)
        self.assertAlmostEqual(cancel[0], 0.0)
        for y in [0.0, 1.0, 0.5]:
            np.testing.assert_allclose(
                amp + cancel, v.loss(z, y).mean(0) - v.loss(z.mean(0), y), atol=1e-14
            )
        np.testing.assert_allclose(v.gap_parts(-z), (amp, cancel), atol=1e-14)

    def test_projection_preserves_sign_and_strength(self):
        z = v.residual(np.array([[1.0, 5.0], [2.0, -4.0], [1.0, 0.0]]))
        for b in [0.4, -0.2]:
            result = v.projection(z, z * b, [1.0, 4.0])
            self.assertAlmostEqual(result["slope"], b)
            self.assertAlmostEqual(result["corr"], np.sign(b))
            self.assertAlmostEqual(result["r2"], 1.0)

    def test_record_mass_and_singleton(self):
        ds = SimpleNamespace(
            ia=np.array([0, 1, 1, 2]),
            ib=np.array([1, 2, 3, 3]),
            weight=np.array([2.0, 1.0, 1.0, 1.0]),
            ids=[0, 1, 2, 3, 4],
            rows=pd.DataFrame(
                dict(player_id=[0, 0, 1, 1, 1, 2], beatmap_id=[0, 1, 1, 2, 3, 4])
            ),
        )
        np.testing.assert_equal(v.support(ds), [1, 2, 1, 1, 0])

    def test_guard(self):
        with self.assertRaises(ValueError):
            v.inputs(SimpleNamespace(val=SimpleNamespace(split="test")), "S")
        with self.assertRaises(ValueError):
            v.normalize(np.zeros((2, 3)), [1.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
