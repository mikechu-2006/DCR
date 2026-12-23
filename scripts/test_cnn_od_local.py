"""Synthetic checks of OD sensitivity heads using frozen CNN outputs."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history import square_threshold  # noqa: E402
from dcr.cnn_od_local import SensitivityHead  # noqa: E402


class SensitivityHeadTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(138)
        self.h = torch.randn(3, 19, 96, generator=rng).bfloat16()
        self.r = torch.randn(3, 19, generator=rng)
        self.p = torch.randint(0, 5, (3, 19), generator=rng).float()
        self.z = torch.tensor([1.6, -.55, -.15])
        self.v = torch.randn(96, generator=rng) * .035

    def test_initialization(self):
        d0, w0 = square_threshold(self.r, self.p, delta=.16)
        gradients = []
        for arm, count in zip("ABCDE", (1, 97, 97, 4, 100), strict=True):
            head = SensitivityHead(arm, .046)
            self.assertEqual(sum(p.numel() for p in head.parameters()), count)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                score, info = head(self.h, self.r, self.p, self.z, return_details=True)
            self.assertEqual(score.dtype, torch.float32)
            torch.testing.assert_close(score, d0 + .046 * self.z, rtol=0, atol=0)
            torch.testing.assert_close(info["d0"], d0)
            torch.testing.assert_close(info["w0"], w0)
            torch.testing.assert_close(info["w"], w0)
            torch.testing.assert_close(info["s"], torch.full_like(self.r, .046))
            score.sum().backward()
            torch.testing.assert_close(head.alpha.grad.sum(), self.z.sum())
            if arm in "BCE":
                self.assertGreater(head.v.grad.norm().item(), 0.)
                gradients.append(head.v.grad)
        for grad in gradients[1:]:
            torch.testing.assert_close(grad, gradients[0])

    def test_monotone_and_derivatives(self):
        h = self.h.requires_grad_()
        r = self.r.requires_grad_()
        for arm in "ABCDE":
            head = SensitivityHead(arm, .046)
            if arm in "BCE":
                with torch.no_grad():
                    head.v.copy_(self.v)
            z = self.z.clone().requires_grad_()
            score, info = head(h, r, self.p, z, return_details=True)
            torch.testing.assert_close(score, head(h, r, self.p, z), rtol=0, atol=0)
            self.assertTrue((info["s"] >= 0).all())
            self.assertTrue((score <= head(h, r, self.p, z + .3)).all())
            if arm in "CE":
                ref, weights = square_threshold(r + info["s"] * z[:, None], self.p, delta=.16)
                torch.testing.assert_close(info["w"], weights)
            else:
                ref = info["d0"] + (info["s"] * info["w0"]).sum(-1) * z
            torch.testing.assert_close(score, ref)
            score.sum().backward()
            torch.testing.assert_close(z.grad, (info["s"] * info["w"]).sum(-1))
            self.assertIsNone(h.grad)
            self.assertIsNone(r.grad)
            if arm in "BCE":
                # Independent directional finite difference after leaving v=0.
                with torch.no_grad():
                    values = []
                    for scale in (1.01, .99):
                        head.v.copy_(self.v * scale)
                        values.append(head(h, r, self.p, z).sum())
                    diff = (values[0] - values[1]) / .02
                torch.testing.assert_close(head.v.grad @ self.v, diff, atol=6e-5, rtol=1e-3)

    def test_masking(self):
        for arm in "ABCDE":
            head = SensitivityHead(arm, .046)
            with torch.no_grad():
                if arm in "BCE":
                    head.v.copy_(self.v)
                h, r = self.h.clone(), self.r.clone()
                h[self.p == 0] = 999.
                r[self.p == 0] = 999.
                orig = head(self.h, self.r, self.p, self.z)
                score, info = head(h, r, self.p, self.z, return_details=True)
                torch.testing.assert_close(score, orig, rtol=0, atol=0)
                self.assertFalse(info["w"][self.p == 0].count_nonzero())

    def test_change_of_active_positions(self):
        b, c = SensitivityHead("B", .4), SensitivityHead("C", .4)
        h = torch.zeros(1, 2, 96)
        h[0, :, 0] = torch.tensor([-1., 1.])
        r = torch.tensor([[.8, 0.]])
        p = torch.ones_like(r)
        with torch.no_grad():
            b.v[0] = .5
            c.load_state_dict(b.state_dict())
        z = torch.zeros(1, requires_grad=True)
        at_mean = [model(h, r, p, z) for model in (b, c)]
        torch.testing.assert_close(*at_mean)
        torch.testing.assert_close(*(torch.autograd.grad(x.sum(), z)[0] for x in at_mean))
        fixed, bf = b(h, r, p, z + 2, return_details=True)
        moved, cf = c(h, r, p, z + 2, return_details=True)
        torch.testing.assert_close(bf["w"], torch.tensor([[1., 0.]]))
        torch.testing.assert_close(cf["w"], torch.tensor([[0., 1.]]))
        self.assertGreater(moved.item(), fixed.item())

    def test_piecewise_value_and_gradient(self):
        z = torch.tensor([-10., -1.5, -1., -.5, 0., .5, 1., 1.5, 3.], requires_grad=True)
        # Exact response and right derivative, including both outside intervals.
        expected = torch.tensor([-1.1, -.25, -.2, -.1, 0., .15, .3, .5, 1.1])
        slopes = torch.tensor([.1, .1, .2, .2, .3, .3, .4, .4, .4])
        h = self.h[:1].expand(len(z), -1, -1)
        r = self.r[:1].expand(len(z), -1)
        p = self.p[:1].expand(len(z), -1)
        for arm in "DE":
            head = SensitivityHead(arm, .046)
            with torch.no_grad():
                head.alpha.copy_(torch.tensor([.1, .2, .3, .4]))
                if arm == "E":
                    head.v.copy_(self.v)
            score, info = head(h, r, p, z, return_details=True)
            scale = torch.ones_like(r)
            if arm == "E":
                scale += torch.tanh(torch.nn.functional.layer_norm(h.float(), (96,)) @ self.v)
            ref, weights = square_threshold(r + expected[:, None] * scale, p, delta=.16)
            torch.testing.assert_close(score, ref)
            torch.testing.assert_close(info["w"], weights)
            torch.testing.assert_close(info["s"], slopes[:, None] * scale)
            self.assertTrue((score.diff() >= 0).all())
            dz, da = torch.autograd.grad(score.sum(), (z, head.alpha))
            torch.testing.assert_close(dz, (weights * scale).sum(-1) * slopes)
            self.assertTrue((dz >= 0).all())
            # For z<0, the integrals with respect to the lower slopes are negative.
            lengths = torch.stack(((z + 1).clamp(max=0), z.clamp(-1, 0),
                                   z.clamp(0, 1), (z - 1).clamp(min=0)), dim=1)
            torch.testing.assert_close(da, lengths.T @ (weights * scale).sum(-1))

    def test_tied_slopes(self):
        z = torch.tensor([-8.3, 0., 2.75])
        for linear, nonlinear in (("A", "D"), ("C", "E")):
            left, right = SensitivityHead(linear, .046), SensitivityHead(nonlinear, .046)
            if linear == "C":
                with torch.no_grad():
                    left.v.copy_(self.v)
                    right.v.copy_(self.v)
            point = (self.h, self.r, self.p, z)
            torch.testing.assert_close(left(*point), right(*point), rtol=0, atol=0)

    def test_input_validation(self):
        for arm, alpha in (("F", .1), ("B", -.1), ("A", float("nan"))):
            with self.assertRaises(ValueError):
                SensitivityHead(arm, alpha)
        head = SensitivityHead("C", .046)
        with self.assertRaises(ValueError):
            head(self.h, self.r, self.p, self.z[:, None])
        with self.assertRaises(ValueError):
            head(self.h, self.r, self.p * 0, self.z)


if __name__ == "__main__":
    unittest.main()
