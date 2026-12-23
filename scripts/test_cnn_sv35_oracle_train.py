"""Correctness checks for per-record regression and BT teacher relabeling."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.special import expit

from scripts import cnn_sv35_oracle_train as run


class OracleTrainTests(unittest.TestCase):
    def test_stationarity_and_separation(self):
        a = np.array([0, 0, 1, 2, 2, 3, 1])
        b = np.array([1, 1, 2, 0, 3, 4, 2])
        y = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5])
        w = np.array([2.0, 4.0, 1.0, 3.0, 1.0, 2.0, 1.0])
        teacher, core, stats = run.teacher.teacher(5, a, b, y, w)
        np.testing.assert_array_equal(core, [1, 1, 1, 0, 0])
        self.assertEqual(stats["separated"], 2)
        self.assertLess(stats["bt_infimum_estimate"], stats["finite_nll"])
        self.assertLess(stats["residual_l1"], 1e-6)
        self.assertAlmostEqual(w @ (teacher[a] + teacher[b]), 0.0, places=10)
        q = run.relabel(
            (list(range(5)), a, b, y, w),
            "soft",
            dict(enumerate(teacher)),
            dict(enumerate(core)),
        )[3]
        np.testing.assert_array_equal(q[4:6], y[4:6])
        x = np.array([2.0, -4.0, 0.3, 0.0, 20.0])
        self.assertLess(abs((x[b] - x[a]) @ (w * (q - y))) / w.sum(), 1e-6)

    def test_ties_and_target_direction(self):
        a = np.array([0, 1, 2, 1])
        b = np.array([1, 0, 1, 2])
        y = np.array([1.0, 0.0, 0.5, 0.5])
        item = ([7, 9, 11], a, b, y, np.ones(4) / 4)
        for d in (0, 9):
            s = {7: d - 1.0, 9: d + 2.0, 11: d + 4.0}
            args = (s, {7: True, 9: True, 11: False})
            q = run.relabel(item, "soft", *args)[3]
            np.testing.assert_allclose(q, [expit(3), expit(-3), 0.5, 0.5])
            self.assertIs(run.relabel(item, "bt", *args), item)

    def test_endpoint_weights_and_microbatches(self):
        ids = [41, 16, 51, 33]
        a = np.array([0, 0, 1, 2])
        b = np.array([1, 2, 2, 3])
        w = np.array([1 / 6, 1 / 6, 1 / 6, 0.5], dtype=np.float32)
        s = np.array([1.0, -0.5, 0.25, -1.0])
        item = run.relabel((ids, a, b, np.zeros(4), w), "mse", dict(zip(ids, s)), {})
        np.testing.assert_allclose(item[4], [1 / 6, 1 / 6, 5 / 12, 1 / 4])
        model = torch.nn.Linear(1, 4, bias=False)
        model.weight.data.fill_(0.5)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)

        class Cache:
            frames = dict.fromkeys(ids, 6)

        def forward(model, cache, group, device):
            return model.weight[[ids.index(k) for k in group], 0]

        with patch.object(run.job.train, "forward", forward):
            for cap in [12, 100]:
                val, _ = run.mse_step(model, opt, Cache(), item, "cpu", cap)
                expect = (
                    run.MSE_SCALE * (w @ ((0.5 - s[a]) ** 2 + (0.5 - s[b]) ** 2)) / 2
                )
                self.assertAlmostEqual(val, expect, places=6)
                np.testing.assert_allclose(
                    model.weight.grad[:, 0].numpy(),
                    2 * run.MSE_SCALE * item[-1] * (0.5 - s),
                    atol=2e-7,
                )

    def test_no_mixed_external_scc(self):
        with self.assertRaisesRegex(ValueError, "singleton"):
            run.teacher.teacher(
                4, np.array([0, 2]), np.array([1, 3]), np.full(2, 0.5), np.ones(2)
            )


if __name__ == "__main__":
    unittest.main()
