"""Check the averaging identities on small, exact-to-roundoff cases."""

from types import SimpleNamespace
import unittest

import numpy as np

from scripts import cnn_sv35_ensemble as model


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1.0, -2.0, 0.5], [2.0, 1.0, -0.5], [-2.0, 0.2, 0.1]])
        self.y = np.array([0.0, 0.5, 1.0])

    def test_gap_independent_of_labels(self):
        g, _ = model.contrasts(self.x, self.y)
        reverse, _ = model.contrasts(self.x, 1 - self.y)
        np.testing.assert_allclose(g, reverse, atol=1e-14)
        self.assertTrue(np.all(g > 0))
        zero, _ = model.contrasts(np.repeat(self.x[:1], 3, axis=0), self.y)
        np.testing.assert_allclose(zero, 0, atol=1e-14)

    def test_calibration_chain_and_flip_accounting(self):
        values, z = model.decompose(self.x, [0.7, 0.9, 1.3], 0.8, self.y)
        np.testing.assert_allclose(z, 0.8 * self.x.mean(0))
        np.testing.assert_allclose(
            values["single"] - values["raw_mean"],
            sum(values[k] for k in ["jensen", "reweight", "rescale"]),
        )
        np.testing.assert_allclose(
            values["review_correct"] - values["review_incorrect"],
            values["ensemble_acc"] - values["single_acc"],
        )

    def test_all_agree_yet_positive_gap(self):
        x = np.abs(self.x)
        v, _ = model.decompose(x, [1.0, 1.0, 1.0], 1.0, self.y)
        self.assertTrue(v["same"].all())
        self.assertTrue(np.all(v["gain"] > 0))
        np.testing.assert_allclose(v["gain"], v["jensen"])
        np.testing.assert_equal(v["single_acc"], v["ensemble_acc"])

    def test_unequal_component_losses(self):
        ds = SimpleNamespace(y=self.y, weight=np.array([1.0, 3.0, 2.0]))
        a, b = self.x[:2]
        (row,) = model.dcr_comparison(ds, a, b, {"all": np.ones(3, dtype=bool)})
        self.assertAlmostEqual(row["gain_vs_H60x3"], row["jensen"] - row["penalty"])
        self.assertAlmostEqual(row["gain_vs_H60x3"], row["H60x3"] - row["mixture"])

    def test_reject_test_fit(self):
        with self.assertRaises(ValueError):
            model.seed_models(SimpleNamespace(split="test"), self.x, self.x)


if __name__ == "__main__":
    unittest.main()
