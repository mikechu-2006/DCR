"""Check the memory lag diagnostic against analytic and numerical derivatives."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history import CNNHistory  # noqa: E402
from scripts.cnn_history_lags import jacobian_norms, profile  # noqa: E402


class TestLags(unittest.TestCase):
    def test_ema(self):
        h = CNNHistory("B").history.requires_grad_(False)
        norms = jacobian_norms(h, torch.ones(2, 12, 300), torch.tensor([281, 300]))
        decay = h.log_decay.double()
        lag = torch.arange(14)[:, None]
        exact = (-decay.expm1() * (decay * lag).exp() * h.value.flatten()).norm(dim=1)
        torch.testing.assert_close(norms, exact.expand(2, -1))
        self.assertFalse(h.encoder._forward_hooks)
        self.assertEqual(profile(np.array([[9., 1., 0.]]))["median_seconds_90"], .2)

    def test_gru(self):
        h = CNNHistory("C").history.eval().double().requires_grad_(False)
        raw = torch.ones(1, 12, 80, dtype=torch.float64)
        lengths = torch.tensor([80])
        actual = jacobian_norms(h, raw, lengths)
        u = h.encoder(raw, lengths)[:, :-1].clone()

        def score(inp):
            return h.project(h.gru(inp)[0][:, -1])

        # Perturb all 64 features of each of the three buckets, one at a time.
        eps = 1e-5
        change = torch.eye(192, dtype=u.dtype).reshape(192, 3, 64) * eps
        jac = (score(u + change) - score(u - change)) / (2 * eps)
        expected = jac.reshape(3, 64, 4).norm(dim=(1, 2)).flip(0)
        torch.testing.assert_close(actual[0], expected)


if __name__ == "__main__":
    unittest.main()
