#!/usr/bin/env python3
"""Unit tests for dcr.threshold_pool.

Covers the closed form, gradients, padding, the stable-LN 0.5/0.5 mass,
the fixed-active-set affine identity, ragged/dense equivalence and the
long-chart chunked score.  Run with:

    python scripts/test_threshold_pool.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dcr.threshold_pool import (  # noqa: E402
    chunked_chart_score,
    threshold_pool,
    threshold_pool_segments,
)


def _bisect_x(d, p, delta, c=None, iters=200):
    d = np.asarray(d, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    w = p if c is None else p * np.asarray(c, dtype=np.float64)
    P = p.sum()
    T = float(delta) * P
    if P <= 0:
        return 0.0
    wpos = w[w > 0]
    lo = float(d.min()) - (T / float(wpos.min()) + 1.0)
    hi = float(d.max()) + 1.0

    def f(x):
        return float((w * np.maximum(d - x, 0.0)).sum() - T)

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class TestClosedForm(unittest.TestCase):
    def test_single_token(self):
        x, act, _ = threshold_pool(
            torch.tensor([[1.0]]), torch.tensor([[1.0]]), delta=0.035
        )
        self.assertAlmostEqual(float(x[0]), 0.965, places=6)
        self.assertTrue(bool(act[0, 0]))

    def test_water_segments(self):
        d = torch.cat([torch.ones(900), torch.full((100,), 0.2)])
        p = torch.ones(1000)
        x, _, _ = threshold_pool(d[None], p[None], delta=0.035)
        self.assertAlmostEqual(float(x[0]), 0.96111, places=5)
        d2 = torch.cat([torch.ones(900), torch.full((200,), 0.2)])
        p2 = torch.ones(1100)
        x2, _, _ = threshold_pool(d2[None], p2[None], delta=0.035)
        self.assertAlmostEqual(float(x2[0]), 0.95722, places=5)

    def test_empty_tokens_do_not_matter(self):
        d = torch.tensor([[1.0, 0.2]])
        p = torch.tensor([[1.0, 1.0]])
        x0, _, _ = threshold_pool(d, p, delta=0.035)
        d2 = torch.cat([d, torch.tensor([[99.0]])], dim=1)
        p2 = torch.cat([p, torch.tensor([[0.0]])], dim=1)
        x1, _, _ = threshold_pool(d2, p2, delta=0.035)
        self.assertAlmostEqual(float(x0[0]), float(x1[0]), places=6)

    def test_p_mass_equivalent_to_duplicates(self):
        d = torch.tensor([[1.0, 0.2]])
        p = torch.tensor([[2.0, 1.0]])
        x0, _, _ = threshold_pool(d, p, delta=0.035)
        d2 = torch.tensor([[1.0, 1.0, 0.2]])
        p2 = torch.tensor([[1.0, 1.0, 1.0]])
        x1, _, _ = threshold_pool(d2, p2, delta=0.035)
        self.assertAlmostEqual(float(x0[0]), float(x1[0]), places=6)

    def test_stable_ln_half_mass(self):
        d = torch.tensor([[1.0, 0.2]])
        p = torch.tensor([[0.5, 0.5]])
        x, act, diag = threshold_pool(d, p, delta=0.035)
        # P=1, T=0.035; head candidate 1-0.035/0.5=0.93, both 0.565
        self.assertAlmostEqual(float(x[0]), 0.93, places=6)
        self.assertAlmostEqual(float(diag["P"][0]), 1.0, places=6)
        self.assertTrue(bool(act[0, 0]))
        self.assertFalse(bool(act[0, 1]))

    def test_delta_zero_is_max(self):
        d = torch.tensor([[0.3, 1.2, 0.7]])
        p = torch.ones(1, 3)
        x, _, _ = threshold_pool(d, p, delta=0.0)
        self.assertAlmostEqual(float(x[0]), 1.2, places=6)

    def test_delta_large_is_notemean_minus_delta(self):
        d = torch.tensor([[0.3, 1.2, 0.7]])
        p = torch.tensor([[1.0, 2.0, 1.0]])
        delta = 10.0
        x, act, _ = threshold_pool(d, p, delta=delta)
        notemean = float((d * p).sum() / p.sum())
        self.assertAlmostEqual(float(x[0]), notemean - delta, places=5)
        self.assertTrue(bool(act.all()))

    def test_c_scales_budget(self):
        d = torch.tensor([[1.0, 0.2]])
        p = torch.ones(1, 2)
        x0, _, _ = threshold_pool(d, p, delta=0.035, c=torch.tensor([[2.0, 2.0]]))
        x1, _, _ = threshold_pool(d, p, delta=0.0175)
        self.assertAlmostEqual(float(x0[0]), float(x1[0]), places=5)

    def test_chunked_ln_different_chunks(self):
        d = torch.tensor([[1.0, 0.2, 0.5]])
        p = torch.tensor([[0.5, 0.5, 1.0]])
        w = torch.tensor([[0, 0, 24]])
        score, chunks = chunked_chart_score(d[0], p[0], w[0], delta=0.035)
        x0, _, _ = threshold_pool(d[:, :2], p[:, :2], delta=0.035)
        x1, _, _ = threshold_pool(d[:, 2:], p[:, 2:], delta=0.035)
        P0, P1 = float(p[0, :2].sum()), float(p[0, 2:].sum())
        expected = (float(x0[0]) * P0 + float(x1[0]) * P1) / (P0 + P1)
        self.assertAlmostEqual(float(score), expected, places=6)
        self.assertEqual(len(chunks), 2)


class TestGradients(unittest.TestCase):
    def test_inactive_gradient_zero(self):
        d = torch.tensor([[1.0, 0.2]], requires_grad=True)
        p = torch.ones(1, 2)
        x, act, _ = threshold_pool(d, p, delta=0.035)
        x.sum().backward()
        self.assertFalse(bool(act[0, 1]))
        self.assertEqual(float(d.grad[0, 1]), 0.0)
        self.assertGreater(float(d.grad[0, 0]), 0.0)

    def test_active_gradient_sums_to_one(self):
        d = torch.tensor([[1.0, 0.9, 0.2, 0.1]], requires_grad=True)
        p = torch.tensor([[2.0, 1.0, 1.0, 0.5]])
        x, act, _ = threshold_pool(d, p, delta=0.05)
        x.sum().backward()
        self.assertAlmostEqual(float(d.grad.sum()), 1.0, places=5)
        for j in range(4):
            if not bool(act[0, j]):
                self.assertEqual(float(d.grad[0, j]), 0.0)

    def test_finite_difference(self):
        torch.manual_seed(0)
        d = torch.randn(1, 8, dtype=torch.float64) * 0.5 + 1.0
        p = torch.rand(1, 8, dtype=torch.float64) + 0.5
        d32 = d.float().requires_grad_(True)
        x, act, _ = threshold_pool(d32, p.float(), delta=0.05)
        x.sum().backward()
        eps = 1e-4
        for j in range(8):
            if not bool(act[0, j]):
                continue
            dp = d32.detach().clone()
            dm = d32.detach().clone()
            dp[0, j] += eps
            dm[0, j] -= eps
            xp, _, _ = threshold_pool(dp, p.float(), delta=0.05)
            xm, _, _ = threshold_pool(dm, p.float(), delta=0.05)
            fd = (float(xp[0]) - float(xm[0])) / (2 * eps)
            self.assertLess(
                abs(float(d32.grad[0, j]) - fd), 5e-3,
                msg=f"token {j}",
            )


class TestIdentityAndReference(unittest.TestCase):
    def test_fixed_active_set_affine(self):
        torch.manual_seed(1)
        for _ in range(10):
            K = int(torch.randint(2, 12, (1,)))
            d = torch.randn(1, K) + 1.0
            p = torch.rand(1, K) + 0.2
            delta = float(torch.rand(1) * 0.2 + 0.01)
            x, act, _ = threshold_pool(d, p, delta=delta)
            A = act
            P = float((p * A).sum())
            xa = (float((p * A * d).sum()) - delta * float(p.sum())) / P
            self.assertAlmostEqual(float(x[0]), xa, places=5)

    def test_random_vs_bisection(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            K = int(rng.integers(2, 30))
            d = rng.normal(1.0, 0.5, size=K)
            p = rng.uniform(0.5, 2.0, size=K)
            delta = float(rng.uniform(0.01, 0.3))
            x, _, _ = threshold_pool(
                torch.tensor(d[None], dtype=torch.float32),
                torch.tensor(p[None], dtype=torch.float32),
                delta=delta,
            )
            ref = _bisect_x(d, p, delta)
            self.assertLess(abs(float(x[0]) - ref), 1e-5)

    def test_bf16_input_is_computed_in_fp32(self):
        torch.manual_seed(2)
        d = torch.randn(1, 16) + 1.0
        p = torch.rand(1, 16) + 0.2
        x32, _, _ = threshold_pool(d, p, delta=0.05)
        xbf, _, _ = threshold_pool(
            d.bfloat16(), p.bfloat16(), delta=0.05
        )
        xref, _, _ = threshold_pool(
            d.bfloat16().float(), p.bfloat16().float(), delta=0.05
        )
        self.assertLess(abs(float(xbf[0]) - float(xref[0])), 1e-6)
        self.assertLess(abs(float(xbf[0]) - float(x32[0])), 1e-2)

    def test_padding_mask(self):
        d = torch.tensor([[1.0, 5.0]])
        p = torch.tensor([[1.0, 1.0]])
        valid = torch.tensor([[True, False]])
        x0, act, _ = threshold_pool(d, p, valid=valid, delta=0.035)
        x1, _, _ = threshold_pool(d[:, :1], p[:, :1], delta=0.035)
        self.assertAlmostEqual(float(x0[0]), float(x1[0]), places=6)
        self.assertFalse(bool(act[0, 1]))

    def test_all_zero_p(self):
        d = torch.tensor([[1.0, 2.0]])
        p = torch.zeros(1, 2)
        x, act, diag = threshold_pool(d, p, delta=0.035)
        self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(float(x[0]), 0.0)
        self.assertFalse(bool(act.any()))
        self.assertTrue(bool(diag["invalid"][0]))

    def test_deterministic(self):
        torch.manual_seed(3)
        d = torch.randn(2, 20)
        p = torch.rand(2, 20) + 0.1
        x0, a0, _ = threshold_pool(d, p, delta=0.07)
        x1, a1, _ = threshold_pool(d, p, delta=0.07)
        self.assertTrue(torch.equal(x0, x1))
        self.assertTrue(torch.equal(a0, a1))

    def test_dense_vs_segments(self):
        torch.manual_seed(4)
        charts = []
        ptr = [0]
        for _ in range(5):
            K = int(torch.randint(1, 10, (1,)))
            charts.append((torch.randn(K) + 1.0, torch.rand(K) + 0.2))
            ptr.append(ptr[-1] + K)
        d = torch.cat([c[0] for c in charts])
        p = torch.cat([c[1] for c in charts])
        x_seg, act_seg, _ = threshold_pool_segments(d, p, ptr, delta=0.05)
        Kmax = max(c[0].numel() for c in charts)
        dd = torch.zeros(len(charts), Kmax)
        pp = torch.zeros(len(charts), Kmax)
        for i, (di, pi) in enumerate(charts):
            dd[i, : di.numel()] = di
            pp[i, : pi.numel()] = pi
        x_den, act_den, _ = threshold_pool(dd, pp, delta=0.05)
        self.assertTrue(torch.allclose(x_seg, x_den, atol=1e-6))
        self.assertEqual(int(act_seg.sum()), int(act_den.sum()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
