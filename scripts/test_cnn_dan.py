"""CPU regression checks for the 96.5% OD and tempo comparisons."""
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_dan import ARMS, SCALES, TARGET, DanCNN  # noqa: E402
from dcr.cnn_history import CNNHistory, square_threshold  # noqa: E402


class DanCNNTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(min(threads, 2))

    def setUp(self):
        self.n = torch.tensor([1, 89, 140])
        self.x = torch.randn(3, 19, 140, generator=torch.Generator().manual_seed(82))
        self.od = torch.tensor([-1.5, .2, 1.])
        self.valid = torch.arange(140)[None, :] < self.n[:, None]
        self.p = self.valid[:, ::2].float()
        self.p[:, ::3] *= 2

    def test_training_masks_and_paired_initialization(self):
        drops = dict(base=(), od_head=(), od_input=(), od_both=(), no_bpm=(12,),
                     no_beat=(13, 14), no_bar=(15, 16), no_phase=tuple(range(13, 17)),
                     no_tempo=tuple(range(12, 17)))
        self.assertEqual(ARMS, tuple(drops))
        first = DanCNN(2, "base", 1)
        ref = CNNHistory("A", seed=1)
        self.assertIsNone(first.history)
        torch.testing.assert_close(first.local.conv1.weight[:, :19], ref.local.conv1.weight[:, :19])
        self.assertEqual(first.local.conv1.weight[:, 19].count_nonzero().item(), 0)
        self.assertEqual(first.od_slope.item(), 0)
        for arm, removed in drops.items():
            with self.subTest(arm=arm):
                model = DanCNN(2, arm, 1)
                torch.testing.assert_close(model.state_dict(), first.state_dict(), rtol=0, atol=0)
                early, late = arm in ("od_input", "od_both"), arm in ("od_head", "od_both")
                captured = []
                hook = model.local.conv1.register_forward_pre_hook(
                    lambda _, args: captured.append(args[0].detach()))
                try:
                    score = model(self.x, self.od, self.p, self.n)
                finally:
                    hook.remove()
                expected = self.x * self.valid[:, None]
                expected[:, list(removed)] = 0
                extra = self.od[:, None] * self.valid * early
                torch.testing.assert_close(captured[0], torch.cat([expected, extra[:, None]], 1))
                (score[2] - score[0]).backward()
                grad = model.local.conv1.weight.grad
                self.assertTrue(torch.isfinite(grad).all())
                unused = (grad.abs().sum((0, 2)) == 0).nonzero().flatten().tolist()
                self.assertEqual(unused, list(removed) + ([] if early else [19]))
                if late:
                    self.assertEqual(model.od_slope.grad.item(), (self.od[2] - self.od[0]).item())
                else:
                    self.assertIsNone(model.od_slope.grad)

    def test_budget_and_implicit_gradient(self):
        self.assertEqual(TARGET, .965)
        self.assertEqual(SCALES, {2: .4})
        model = DanCNN(2, "od_both", 0)
        with torch.no_grad():
            model.od_slope.fill_(.25)
            model.local.conv1.weight[:, 19, 2] = torch.linspace(-.3, .3, 64)
        score, details = model(self.x, self.od, self.p, self.n, return_details=True)
        torch.testing.assert_close(details["shift"], .25 * self.od)
        r = details["r"]
        torch.testing.assert_close(score, square_threshold(r, self.p, delta=.16)[0] + .25*self.od)
        gap = (r - (score - .25 * self.od)[:, None]).relu()
        residual = (self.p * gap.square()).sum(1) / self.p.sum(1)
        torch.testing.assert_close(residual, torch.full_like(residual, .16), rtol=1e-5, atol=1e-6)
        expected = self.p * gap
        grad, = torch.autograd.grad(score.sum(), r)
        torch.testing.assert_close(grad, expected / expected.sum(1, keepdim=True))
        longer = model(F.pad(self.x, (0, 40), value=42.), self.od, F.pad(self.p, (0, 20)), self.n)
        torch.testing.assert_close(longer, score)

    def test_reject_wrong_inputs(self):
        model = DanCNN(2, "base", 0)
        with self.assertRaises(ValueError):
            model(torch.ones(3, 20, 140), self.od, self.p, self.n)
        with self.assertRaises(ValueError):
            model(self.x, self.od, self.p[:, :-1], self.n)
        with self.assertRaises(ValueError):
            DanCNN(1, "base", 0)
        with self.assertRaises(ValueError):
            DanCNN(3, "base", 0)
        with self.assertRaises(ValueError):
            DanCNN(2, "no_kiai", 0)


if __name__ == "__main__":
    unittest.main()
