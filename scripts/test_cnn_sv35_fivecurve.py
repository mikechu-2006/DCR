"""Tiny five-member examples for the SV35 seed curve."""

from itertools import combinations
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import cnn_sv35_fivecurve as curve


class FiveCurveTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(55).normal(size=(5, 6))
        self.ds = SimpleNamespace(
            ids=list(range(6)),
            split="val",
            ia=np.arange(5),
            ib=np.arange(1, 6),
            weight=np.array([2.0, 1.0, 0.5, 0.3, 1.1]),
            y=np.array([0.0, 1.0, 1.0, 0.5, 1.0]),
            account=np.array([0, 0, 1, 1, 2]),
        )
        self.ds.evaluate = lambda scores: {"beta": 0.7 + abs(scores[0])}

        def losses(x, b):
            z = b * (x[self.ds.ib] - x[self.ds.ia])
            return np.logaddexp(0.0, z) - self.ds.y * z

        self.ds.losses = losses
        self.w = curve.coefficients(self.ds, self.x)

    def test_individual_and_refit(self):
        self.assertEqual(len(self.w["raw"]), 31)
        for ids, coef in self.w["raw"].items():
            mean = self.x[list(ids)].mean(0)
            np.testing.assert_allclose(coef @ self.x, mean * (0.7 + abs(mean[0])))
            component = self.x[list(ids)]
            slopes = 0.7 + np.abs(component[:, 0:1])
            pooled = (slopes * component).mean(0)
            np.testing.assert_allclose(self.w["logit"][ids] @ self.x, pooled)
            if len(ids) == 1:
                np.testing.assert_array_equal(self.w["logit"][ids], coef)

    def test_balanced_and_concrete_increments(self):
        _, rows = curve.panels(self.ds, self.x, self.w["logit"])
        nested = list(curve.increments(rows, 5))
        self.assertEqual(len(nested), 75)
        self.assertTrue(any(edge["gain"] < 0 for edge in nested))
        summary = list(curve.summarize(rows, 5, "logit"))
        self.assertEqual([r["subsets"] for r in summary], [5, 10, 10, 5, 1])
        self.assertEqual([r["additions"] for r in summary], [0, 20, 30, 20, 5])
        for i, row in enumerate(summary[1:]):
            self.assertAlmostEqual(
                summary[i]["mean_nll"] - row["mean_nll"], row["gain_from_prev"]
            )
            self.assertGreaterEqual(row["gain_from_prev"], 0)

    def test_original_and_all_triplets_are_different(self):
        means, rows = curve.panels(self.ds, self.x, self.w["raw"])
        with patch.object(curve.study, "DRAWS", 40):
            tests = list(curve.contrasts(self.ds, means, 5, np.arange(6)))
        lookup = {(t["before"], t["after"], t["metric"]): t["gain"] for t in tests}
        actual = rows[(0, 1, 2)]["nll"] - rows[tuple(range(5))]["nll"]
        balanced = (
            np.mean([rows[c]["nll"] for c in combinations(range(5), 3)])
            - rows[tuple(range(5))]["nll"]
        )
        self.assertNotAlmostEqual(actual, balanced)
        self.assertAlmostEqual(lookup["original", "k5", "nll_decrease"], actual)
        self.assertAlmostEqual(lookup["k3", "k5", "nll_decrease"], balanced)
        self.assertAlmostEqual(
            lookup["original", "k3", "nll_decrease"], actual - balanced
        )
        self.assertAlmostEqual(
            lookup["original", "k5", "acc_increase"],
            rows[tuple(range(5))]["accuracy"] - rows[(0, 1, 2)]["accuracy"],
        )

    def test_logit_gain_bound_and_local_expansion(self):
        for scale in (1.0, 1e-3):
            x = self.x * scale
            coef = curve.coefficients(self.ds, x)["logit"]
            info = curve.marginal_scale(self.ds, x, coef)
            means, _ = curve.panels(self.ds, x, coef)
            for k, j in combinations(range(1, 6), 2):
                gain = np.average(
                    means[f"k{k}"][0] - means[f"k{j}"][0], weights=self.ds.weight
                )
                self.assertLessEqual(
                    gain, info["curvature_bound_in_pool"] * (1 / k - 1 / j) + 1e-14
                )
                if scale < 1:
                    self.assertAlmostEqual(
                        gain, info["quadratic"] * (1 / k - 1 / j), delta=1e-12
                    )

    def test_forbid_test_fitting(self):
        self.ds.split = "test"
        with self.assertRaises(ValueError):
            curve.coefficients(self.ds, self.x)
        with self.assertRaises(ValueError):
            curve.marginal_scale(self.ds, self.x, self.w["logit"])


if __name__ == "__main__":
    unittest.main()
