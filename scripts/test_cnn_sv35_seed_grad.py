"""Independent CPU checks for the H60 gradient and optimizer probes."""

import copy
import unittest

import numpy as np
import torch

from scripts import cnn_sv35_seed_adam as adam, cnn_sv35_seed_grad_summary as summary


class GradientChecks(unittest.TestCase):
    def test_derivative(self):
        table = dict(
            ia=np.array([0, 0, 1, 1]),
            ib=np.array([1, 2, 2, 3]),
            y=np.array([1.0, 0.0, 0.5, 1.0]),
            pn=np.array([3, 3, 3, 2]),
            n_players=2,
        )
        x = np.array([0.1, -1.0, 0.5, 0.0])
        loss, grad = adam.f.derivatives(x, table)
        s = torch.tensor(x, requires_grad=True)
        per = torch.nn.functional.binary_cross_entropy_with_logits(
            s[table["ib"]] - s[table["ia"]], torch.tensor(table["y"]), reduction="none"
        )
        target = (per[:3].sum() + 2 * per[-1]) / 5
        target.backward()
        self.assertAlmostEqual(loss, target.item())
        np.testing.assert_allclose(grad, s.grad.numpy(), atol=1e-12)

    def test_variance(self):
        g = np.array([[1.0, 2.0], [-1.0, 2.0], [0.0, 0.25]])
        stats = adam.f.sample.stats(g @ g.T)
        self.assertAlmostEqual(stats["variance"], np.var(g, axis=0, ddof=1).sum())
        self.assertEqual(summary.ratio(6.0, 0.04, 4), 600)

    def test_virtual_steps(self):
        torch.manual_seed(17)
        model = torch.nn.Linear(4, 2)
        opt = torch.optim.AdamW(
            [dict(params=[model.weight], lr=1e-5), dict(params=[model.bias], lr=3e-5)]
        )
        model(torch.randn(2, 4)).sum().backward()
        opt.step()
        before = [p.detach().clone() for p in model.parameters()]
        states = copy.deepcopy(opt.state_dict())
        g = torch.linspace(-1, 1, 10, dtype=torch.float64)
        probe = adam.Probe(model, opt, g)
        a = probe.full()
        opt.zero_grad()
        model(torch.ones(1, 4)).sum().backward()
        probe.measure()
        torch.testing.assert_close(probe.full(), a, rtol=0, atol=0)
        torch.testing.assert_close(list(model.parameters()), before, rtol=0, atol=0)
        torch.testing.assert_close(opt.state_dict(), states, rtol=0, atol=0)
        opt.step()
        delta = torch.cat(
            [(p - b).flatten() for p, b in zip(model.parameters(), before)]
        ).double()
        torch.testing.assert_close(a, torch.stack([delta.norm(), delta.dot(g)]))


if __name__ == "__main__":
    unittest.main()
