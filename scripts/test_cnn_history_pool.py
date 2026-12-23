"""Check the offline aggregation scan against the actual differentiable readouts."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_history_pool import readouts  # noqa: E402
from scripts.cnn_history_pool_train import aggregate  # noqa: E402
from dcr.cnn_history import square_threshold  # noqa: E402


class TestPools(unittest.TestCase):
    def test_equality_and_gradients(self):
        gen = torch.Generator().manual_seed(102)
        p = torch.randint(0, 5, (5, 131), generator=gen).float()
        r = torch.randn(p.shape, generator=gen, requires_grad=True)
        data = [readouts(x.detach().numpy(), w.numpy()) for x, w in zip(r, p)]
        for kind in ("mean", "lme0.3", "p1_0.01"):
            score = aggregate(r, p, kind)
            np.testing.assert_allclose(score.detach().numpy(), [row[kind] for row in data], atol=1e-5)
            grad = torch.autograd.grad(score.sum(), r)[0]
            self.assertTrue(torch.all(grad[p == 0] == 0))
            self.assertTrue(torch.all(grad >= 0))
            torch.testing.assert_close(grad.sum(1), torch.ones(len(p)))
            if kind.startswith("p1"):
                d = (p * (r - score[:, None]).relu()).sum(1) / p.sum(1)
                torch.testing.assert_close(d, torch.full_like(d, 0.01))
                self.assertTrue(torch.all(grad[r < score[:, None]] == 0))
        for scale in (.025, .05, .1, .2, .4, .8):
            score, _ = square_threshold(r, p, scale**2)
            np.testing.assert_allclose(score.detach().numpy(),
                                       [row[f"p2_{scale:g}"] for row in data], atol=1e-5)
        score = aggregate(r, p, "p2_0.3")
        excess = (r - score[:, None]).relu()
        actual = (p * excess.square()).sum(1) / p.sum(1)
        torch.testing.assert_close(actual, torch.full_like(actual, 0.09))
        grad = torch.autograd.grad(score.sum(), r)[0]
        torch.testing.assert_close(grad, p * excess / (p * excess).sum(1, keepdim=True))

    def test_multiplicity_and_padding(self):
        result = readouts(np.array([100, 10, 1]), np.array([0, 2, 98]))
        self.assertEqual(result["maximum"], 10)
        self.assertAlmostEqual(result["top0.01"], 10)
        self.assertAlmostEqual(result["top0.05"], 4.6)
        self.assertAlmostEqual(result["top0.1"], 2.8)
        self.assertAlmostEqual(result["mean"], 1.18)
        for k, v in readouts(np.full(8, -1.5), np.ones(8)).items():
            self.assertAlmostEqual(v, -1.5 - (float(k.split("_")[1]) if "_" in k else 0))


if __name__ == "__main__":
    unittest.main()
