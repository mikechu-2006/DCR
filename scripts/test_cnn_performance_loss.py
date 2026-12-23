"""Numerical checks for the P4 ACC-conditioned objectives."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history import square_threshold  # noqa: E402
from dcr.cnn_performance_loss import group_loss, performance  # noqa: E402


class TestPerformance(unittest.TestCase):
    def test_repeated_chart_different_budgets(self):
        local = torch.tensor([[1., 0., 1., 50.]], dtype=torch.float64, requires_grad=True)
        mass = torch.tensor([[1, 6, 2, 0]]).expand(3, -1)
        budgets = torch.tensor([.01, .02, .05], dtype=torch.float64)
        for power in (1, 2):
            values = performance(local.expand(3, -1), mass, budgets, power)
            torch.testing.assert_close(values, 1 - (3 * budgets) ** (1 / power))
            grad = torch.autograd.grad(values.sum(), local)[0]
            torch.testing.assert_close(grad, torch.tensor([[1., 0., 2., 0.]], dtype=grad.dtype))

    def test_implicit_derivative(self):
        values = torch.tensor([[.3, .33, .31, .37], [.9, .91, .98, 1.]],
                              dtype=torch.float64, requires_grad=True)
        mass = torch.tensor([[1., 1., 2., 0.], [1., 3., 2., 2.]], requires_grad=True)
        budget = torch.tensor([.012, .022], dtype=torch.float64, requires_grad=True)
        for power in (1, 2):
            def fn(x):
                return performance(x, mass, budget, power)
            self.assertTrue(torch.autograd.gradcheck(fn, (values,)))
            pred = fn(values)
            pred.sum().backward()
            self.assertIsNone(mass.grad)
            self.assertIsNone(budget.grad)
            residual = (mass * (values - pred[:, None]).relu() ** power).sum(1) / mass.sum(1)
            torch.testing.assert_close(residual, budget)

    def test_linear_kink(self):
        r = torch.tensor([[0.5, 0.75]], dtype=torch.float64, requires_grad=True)
        value = performance(r, torch.ones_like(r), torch.tensor([.125]), 1)
        grad = torch.autograd.grad(value.sum(), r)[0]
        torch.testing.assert_close(value, torch.tensor([.5], dtype=r.dtype))
        torch.testing.assert_close(grad, torch.tensor([[0., 1.]], dtype=r.dtype))

    def test_fp32_agrees_with_original_square(self):
        gen = torch.Generator().manual_seed(12)
        r = torch.randn(6, 325, generator=gen, requires_grad=True)
        mass = torch.randint(0, 5, r.shape, generator=gen)
        ref, w = square_threshold(r, mass, delta=.04)
        score = performance(r, mass, torch.full((6,), .04), 2)
        torch.testing.assert_close(score, ref)
        torch.testing.assert_close(torch.autograd.grad(score.sum(), r)[0], w)

    def test_mixed_precision(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for power in (1, 2):
                r = torch.tensor([[1., 1.], [.2, .3]], device=device,
                                 dtype=torch.bfloat16, requires_grad=True)
                budget = torch.tensor([.02, .08], device=device)
                with torch.autocast(device, dtype=torch.bfloat16):
                    scores = performance(r, torch.ones_like(r), budget, power)
                    loss = group_loss(scores, torch.tensor([0, 0], device=device),
                                      torch.tensor([2], device=device), "logistic", .01)
                self.assertEqual(scores.dtype, torch.float32)
                self.assertEqual(loss.dtype, torch.float32)
                loss.backward()
                self.assertTrue(torch.isfinite(r.grad).all())
                self.assertGreater(r.grad.abs().sum().item(), 0)
                self.assertEqual(r.grad.dtype, r.dtype)

    def test_invalid_plays(self):
        r = torch.ones(2, 4)
        b = torch.tensor([.03, .08])
        for args in ((r, r, b, 3), (r, -r, b, 1), (r, r * 0, b, 2),
                     (r, r, b[None], 2), (r, r, b * 0, 2), (r, r, b + 1, 1),
                     (r, r, b * math.nan, 1), (r * math.inf, r, b, 1)):
            with self.assertRaises(ValueError):
                performance(*args)


class TestGroupLoss(unittest.TestCase):
    def setUp(self):
        self.scores = torch.tensor([.1, .4, .09, .117, .45, .19, .05],
                                   dtype=torch.float64, requires_grad=True)
        self.group = torch.tensor([0, 1, 0, 0, 1, 0, 0])
        self.size = torch.tensor([5, 2])
        self.tau = .021

    def test_variance_and_pairwise_identity(self):
        samples = [self.scores[self.group == i] for i in (0, 1)]
        var = group_loss(self.scores, self.group, self.size, "variance", self.tau)
        torch.testing.assert_close(var, sum(x.var() for x in samples) / 2)
        # Mean over all distinct pairs of half the squared deviation.
        equivalent = sum(torch.pdist(x[:, None]).square().mean() / 2 for x in samples) / 2
        torch.testing.assert_close(var, equivalent)

    def test_logistic_envelope_and_reference(self):
        tau = self.tau
        for objective in ("variance", "logistic"):
            def fn(x):
                return group_loss(x, self.group, self.size, objective, tau)
            self.assertTrue(torch.autograd.gradcheck(fn, (self.scores,)))
            torch.testing.assert_close(fn(self.scores), fn(self.scores + self.group * 7))
            grad = torch.autograd.grad(fn(self.scores), self.scores)[0]
            for i in (0, 1):
                self.assertAlmostEqual(grad[self.group == i].sum().item(), 0)

        # Independent scalar reference for the optimal Logistic location.
        total = 0.
        for i in (0, 1):
            values = self.scores[self.group == i].tolist()
            lo, hi = min(values), max(values)
            for _ in range(60):
                mid = (lo + hi) / 2
                if sum(math.tanh((x - mid) / (2 * tau)) for x in values) > 0:
                    lo = mid
                else:
                    hi = mid
            total += 8 * tau**2 / (len(values) - 1) * sum(
                math.log(math.cosh((x - mid) / (2 * tau))) for x in values)
        actual = group_loss(self.scores, self.group, self.size, "logistic", tau)
        self.assertAlmostEqual(total / 2, actual.item(), places=12)

    def test_logistic_extremes_and_quadratic_limit(self):
        for factor in (0., 1e-6, 1e5):
            s = self.scores.float() * factor
            robust = group_loss(s, self.group, self.size, "logistic", self.tau)
            var = group_loss(s, self.group, self.size, "variance", self.tau)
            self.assertTrue(torch.isfinite(torch.autograd.grad(robust, s)[0]).all())
            if factor < 1:
                torch.testing.assert_close(robust, var, atol=0, rtol=1e-5)
            else:
                self.assertLess(robust.item(), var.item())

    def test_combined_gradients(self):
        r = torch.stack([self.scores, self.scores + .018], dim=1).detach().requires_grad_()
        budgets = torch.linspace(.02, .08, len(self.scores), dtype=r.dtype)
        for power in (1, 2):
            for objective in ("variance", "logistic"):
                def fn(x):
                    p = performance(x, torch.ones_like(x), budgets, power)
                    return group_loss(p, self.group, self.size, objective, self.tau)
                self.assertTrue(torch.autograd.gradcheck(fn, (r,)))

    def test_invalid_groups(self):
        for args in ((self.group, self.size, "logistic", 0),
                     (self.group, self.size, "logistic", math.inf),
                     (self.group, self.size, "other", .02),
                     (self.group, self.size.flip(0), "variance", .02),
                     (self.group + 1, self.size, "variance", .02)):
            with self.assertRaises(ValueError):
                group_loss(self.scores, *args)


if __name__ == "__main__":
    unittest.main()
