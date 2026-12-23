import unittest
from unittest.mock import patch

import numpy as np

from scripts import cnn_sv35_seed_budget as budget
from scripts import cnn_sv35_seed_factors as factors


class SeedTests(unittest.TestCase):
    def test_direction_in_score_space(self):
        pairs = budget.coverage.Comparisons(
            np.array([0, 0, 1]),
            np.array([1, 2, 2]),
            np.array([0.0, 1.0, 0.5]),
            np.array([1.0, 2.0, 1.0]),
        )
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([1.0, 0.0, 3.0])
        approx = budget.path_effect(pairs, x, y)
        _, g = pairs.loss_gradient(x)
        self.assertAlmostEqual(g @ (y - x), approx["derivative"])
        self.assertLessEqual(approx["derivative"], approx["mean_minus_model"])

    def test_average_over_seeds_vs_time(self):
        y = np.array([1.0, 0.0])
        w = np.array([1.0, 2.0])
        z = np.repeat(np.arange(6.0).reshape(1, 3, 2), 3, axis=0)
        a = budget.time_vs_seeds(z, y, w)
        b = budget.time_vs_seeds(z.transpose(1, 0, 2), y, w)
        self.assertAlmostEqual(a["time_gain"], 0.0)
        self.assertGreater(a["seed_gain"], 0.0)
        self.assertAlmostEqual(a["seed_gain"], b["time_gain"])

    def test_shape_invariance(self):
        x = np.array([[1.0, -1.0, 3.0], [2.0, -2.0, 6.0]])
        q = budget.normalized(x, np.array([1.0, 1.0, 2.0]))
        np.testing.assert_allclose(q[0], q[1])

    def test_order_is_permutation(self):
        plan = list(range(23))
        with patch.object(
            factors.base, "schedules", return_value=(((3, 30), (23, 230)),)
        ):
            ctx = [None, None, None, plan, dict(seed=0)]
            a = factors.plan_for(ctx, "0000")
            self.assertEqual(a, factors.plan_for(ctx, "copy0"))
            self.assertEqual(a, factors.plan_for(ctx, "1110"))
            self.assertEqual(sorted(factors.plan_for(ctx, "order0")), a)
            self.assertNotEqual(factors.plan_for(ctx, "order0"), a)
            self.assertEqual(plan[:3], factors.plan_for(ctx, "W10"))
            with self.assertRaises(ValueError):
                factors.plan_for(ctx, "1111")


if __name__ == "__main__":
    unittest.main()
