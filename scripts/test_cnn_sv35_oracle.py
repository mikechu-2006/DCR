"""Exact small cases for the SV35 test-only diagnostics."""

import unittest

import numpy as np

from scripts import cnn_sv35_oracle as diagnostic


class OracleTests(unittest.TestCase):
    def test_weighted_logistic_solution(self):
        # One upset against three effective wins, plus one isolated chart.
        loss, info = diagnostic.fit_chart_constants(
            3,
            np.array([0, 0]),
            np.array([1, 1]),
            np.array([1.0, 0.0]),
            np.array([3.0, 1.0]),
        )
        np.testing.assert_allclose(loss, -np.log([0.75, 0.25]), atol=1e-8)
        self.assertAlmostEqual(info["nll"], -0.75 * np.log(0.75) - 0.25 * np.log(0.25))
        self.assertEqual(info["isolated"], 1)
        self.assertEqual(info["separated_pairs"], 0)

    def test_separation_stays_in_denominator(self):
        # 0 and 1 tie. 2 always defeats them, 3 always defeats 2.
        loss, info = diagnostic.fit_chart_constants(
            4,
            np.array([0, 0, 2, 2]),
            np.array([1, 2, 1, 3]),
            np.array([0.5, 1.0, 0.0, 1.0]),
            np.array([2.0, 1.0, 1.0, 1.0]),
        )
        np.testing.assert_allclose(loss, [np.log(2.0), 0.0, 0.0, 0.0])
        self.assertAlmostEqual(info["nll"], 2 * np.log(2.0) / 5)
        self.assertEqual(info["separated_pairs"], 3)
        self.assertAlmostEqual(info["separated_mass"], 0.6)

    def test_cycle_and_reversal(self):
        a, b = np.array([0, 1, 2]), np.array([1, 2, 0])
        for x, z, y in [(a, b, np.ones(3)), (b, a, np.zeros(3))]:
            loss, _ = diagnostic.fit_chart_constants(3, x, z, y, np.ones(3))
            np.testing.assert_allclose(loss, np.log(2.0))

    def test_equal_endpoint_masses(self):
        # Two short records and three long records in the same period.
        a, b = np.repeat([0, 1], 3), np.tile([2, 3, 4], 2)
        left, right = diagnostic.endpoint_weights(a, b)
        np.testing.assert_allclose(left + right, 1 / 3 + 1 / 2)
        np.testing.assert_allclose(
            np.bincount(np.r_[a, b], weights=np.r_[left, right]), 1.0
        )

    def test_flat_record_weight_matches_whole_period(self):
        a, b = np.triu_indices(5, 1)
        left, right = diagnostic.endpoint_weights(a, b)
        np.testing.assert_allclose(left + right, 0.5)


if __name__ == "__main__":
    unittest.main()
