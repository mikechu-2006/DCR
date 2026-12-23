"""Numerical parity of the loss replacements and paired sampling."""
import copy
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts import cnn_sv35_nocap_train as exp
from scripts import cnn_sv35_nocap_joint_u as joint
from scripts.test_cnn_sv35_du_train import FakeInputs


class PairedTraining(unittest.TestCase):
    @staticmethod
    def net(variant):
        net = exp.base.NoSV("H60", 0, {"mean": [0.]*20, "std": [1.]*20})
        exp.attach(net, variant)
        return net

    def test_replay_retains_link_gradients(self):
        inputs = FakeInputs()
        item = ([3, 1, 2, 4], [0, 1, 3], [2, 3, 0], [1., 0., .5], [.3, .2, .5])
        for variant in ("B", "C", "R"):
            source = self.net(variant)
            results = []
            for limit in (320, 80):
                model = copy.deepcopy(source)
                opt = torch.optim.SGD(model.parameters(), lr=0.)
                loss, norm = exp.link_step(model, opt, inputs, item, torch.device("cpu"),
                                           limit, variant=variant)
                results.append((loss, norm, torch.cat([p.grad.flatten() for p in model.parameters()])))
                self.assertTrue(model.link.grad.abs().min() > 0)
            torch.testing.assert_close(*results, atol=2e-6, rtol=2e-5)

    def test_optimizer_protects_link_and_u_initially_reproduces_a(self):
        a = self.net("A")
        d = torch.device("cpu")
        inputs = FakeInputs()
        ids = [1, 2, 3, 4]
        base = exp.train.forward(a, inputs, ids, d)
        for arm in exp.LINKS:
            model = self.net(arm)
            torch.testing.assert_close(exp.du.features(model, inputs, ids, d)[:, 0], base, atol=0, rtol=0)
            opt = exp.optimizer(model, "joint")
            params = [p for group in opt.param_groups for p in group["params"]]
            self.assertEqual(len(params), len(set(params)))
            self.assertEqual(set(params), set(model.parameters()))
            if hasattr(model, "link"):
                self.assertEqual(opt.param_groups[-1]["weight_decay"], 0.)
                self.assertIs(opt.param_groups[-1]["params"][0], model.link)

    def test_scale_head_starts_at_b_and_backpropagates_through_both_heads(self):
        inputs = FakeInputs()
        item = ([3, 1, 2, 4], [0, 1, 3], [2, 3, 0], [1., 0., .5], [.3, .2, .5])
        b = self.net("B")
        with torch.no_grad():
            b.link.copy_(torch.tensor([.07, .003]))
        v = copy.deepcopy(b)
        exp.attach(v, "U")
        device = torch.device("cpu")
        direct, _ = exp.link_step(b, torch.optim.SGD(b.parameters(), lr=0.), inputs, item,
                                  device, 320, variant="B")
        results = []
        for limit in (320, 80):
            model = copy.deepcopy(v)
            opt = torch.optim.SGD(model.parameters(), lr=0.)
            loss, norm = joint.step(model, opt, inputs, item, device, limit)
            results.append((loss, norm, torch.cat([p.grad.flatten() for p in model.parameters()])))
            self.assertAlmostEqual(direct, loss, places=6)
            self.assertGreater(model.u_head.weight.grad.abs().sum(), 0.)
            self.assertGreater(model.link.grad.abs().min(), 0.)
        torch.testing.assert_close(*results, atol=2e-6, rtol=2e-5)

    def test_ridge_is_only_difference_and_gradient_is_correct(self):
        x = torch.tensor([-12., -.75, 0., 2., 18.], dtype=torch.float64, requires_grad=True)
        v = torch.tensor([.14, .18], dtype=torch.float64, requires_grad=True)
        zb, pb = exp.link_logits(x, "B", v)
        zr, pr = exp.link_logits(x, "R", v)
        torch.testing.assert_close(zb, zr, atol=0, rtol=0)
        self.assertEqual(pr.item(), 0.)
        torch.testing.assert_close(pb, .005*v.square().sum())
        for variant, start in (("B", [.14, .18]), ("C", [1.3, .02])):
            link = x.new_tensor(start, requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(lambda gap, t: exp.link_logits(gap, variant, t),
                                                     (x, link), eps=1.e-7, atol=1.e-6))

    def test_projection(self):
        for arm in ("B", "R", "C"):
            for init in ([-6., -1.], [7., 5.]):
                v = torch.tensor(init)
                exp.project(arm, v)
                z, _ = exp.link_logits(torch.arange(-20., 21.), arm, v)
                self.assertTrue(torch.isfinite(z).all() and (z.diff() >= 0).all())
                torch.testing.assert_close(z, -z.flip(0))
                if arm != "C":
                    self.assertLessEqual(float(z.abs().max()), 8.)

    def test_local_schedule_roundtrip_if_available(self):
        if not (exp.schedule.PLAN / "plans.json").exists():
            self.skipTest("No published draw archive")
        info = exp.job.read(exp.schedule.PLAN / "plans.json")
        for s in range(3):
            spec = SimpleNamespace(**info["plans"][str(s)])
            plan = exp.schedule.unpack(exp.schedule.PLAN / f"{s}.npz")
            self.assertEqual(exp.train.plan_digest(plan), spec.digest)
            self.assertEqual(exp.train.plan_digest(plan[:spec.steps[1]]), spec.prefix)
            np.testing.assert_array_equal(np.cumsum([len(x[1]) for x in plan])[np.array(spec.steps)-1], spec.views)


if __name__ == "__main__":
    unittest.main()
