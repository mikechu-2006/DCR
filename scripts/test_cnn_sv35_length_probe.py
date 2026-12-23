"""CPU-only probes with synthetic features and chart inputs."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from scripts import cnn_sv35_length_probe as probe


class LengthProbeTests(unittest.TestCase):
    def test_padding_weighting_and_center(self):
        gen = torch.Generator().manual_seed(42)
        h = torch.randn(1, 4, 96, generator=gen)
        p = torch.tensor([[1.0, 0.0, 3.0, 2.0]])
        w = torch.tensor([[0.5, 0.0, 0.0, 0.5]])
        n = torch.tensor([7])
        features = probe.pool(h, p, w, n)
        expected = (h[:, 0] + 3 * h[:, 2] + 2 * h[:, 3]) / 6
        torch.testing.assert_close(features["mean"], F.layer_norm(expected, (96,)))
        torch.testing.assert_close(features["center"], F.layer_norm(h[:, 2], (96,)))
        hard = (h[:, 0] + h[:, 3]) / 2
        torch.testing.assert_close(features["weighted"], F.layer_norm(hard, (96,)))
        padded = probe.pool(
            F.pad(h, (0, 0, 0, 10), value=float("nan")),
            F.pad(p, (0, 10)),
            F.pad(w, (0, 10)),
            n,
        )
        for k, v in features.items():
            torch.testing.assert_close(v, padded[k])
        with self.assertRaises(ValueError):
            probe.pool(h, p, w, n - 1)

    def test_strict_interior(self):
        p = torch.zeros(3, 3100)
        p[0, 1500] = p[1, 1501] = p[2, 1501] = 1
        feats = probe.pool(
            torch.ones(3, 3100, 96), p, p, torch.tensor([6101, 6003, 6004])
        )
        self.assertEqual(feats["interior"].tolist(), [False, False, True])

    def test_batch_matches_scoring_and_removes_hook(self):
        model = probe.ext.base.NoSV(
            "H60", 0, {"mean": [0.0] * 20, "std": [1.0] * 20}
        ).eval()
        x = torch.zeros(1, 20, 40)
        x[0, 0, 2] = 1
        p = torch.zeros(1, 20)
        p[0, 1] = 1
        args = x, torch.tensor([1.0]), p, torch.tensor([25])
        with torch.no_grad():
            model.od_slope.fill_(0.25)
            ref = model(*args).numpy()
        inputs = SimpleNamespace(batch=lambda ids: args)
        output = probe.batch(model, inputs, [1], torch.device("cpu"))
        self.assertFalse(model.local.head._forward_pre_hooks)
        np.testing.assert_allclose(output["score"][:, 0], ref, atol=1e-6)
        np.testing.assert_allclose(output["before_od"][:, 0], ref - 0.25, atol=1e-6)
        np.testing.assert_allclose(output["weighted"], output["center"], atol=1e-6)

    def test_train_only_normalization(self):
        x = np.arange(10, dtype=float)
        target = 0.5 * x + 1
        train = np.column_stack((x, np.ones_like(x)))
        val = np.array([[2.0, 1.0], [6.0, 1.0]])
        pred = probe.ridge(train, target, val)
        np.testing.assert_allclose(
            pred, target.mean() + 0.5 * (val[:, 0] - x.mean()) / (1 + probe.RIDGE)
        )
        np.testing.assert_allclose(
            pred, probe.ridge(train, target, np.vstack((val, [100.0, 1.0])))[:2]
        )
        self.assertEqual(probe.metrics(target, target)["r2"], 1.0)


if __name__ == "__main__":
    unittest.main()
