"""CPU checks for the 12 paired training conditions, without evaluation labels."""

from copy import deepcopy
import os
from types import SimpleNamespace
import unittest

import torch

from scripts import cnn_sv35_factor_train as worker
from scripts.test_cnn_sv35_du_train import FakeInputs


class FactorTraining(unittest.TestCase):
    def test_probabilities_and_gradient(self):
        x = torch.tensor([-8., -.2, 0., 1., 10.], dtype=torch.float64, requires_grad=True)
        link = x.new_tensor([.2, .13], requires_grad=True)
        for kind in worker.LIMIT:
            out = worker.logits(x, link, kind)
            t = x * link[0].exp()
            q = dict(
                bt=t.sigmoid(), sat=(t / (1. + .13 * t.abs())).sigmoid(),
                floor=.13 + .74 * t.sigmoid(),
            )[kind]
            torch.testing.assert_close(out.sigmoid(), q)
            torch.testing.assert_close(out, -worker.logits(-x, link, kind))
            self.assertTrue(torch.autograd.gradcheck(lambda d, v: worker.logits(d, v, kind), (x, link)))

    def test_boundary_and_extreme_reversals(self):
        x = torch.tensor([-2500., -2., 0., .5, 1000.], requires_grad=True)
        for kind, limit in worker.LIMIT.items():
            for shape in (0., .01, limit):
                link = torch.tensor([0., shape], requires_grad=True)
                worker.project(link, kind)
                logits = worker.logits(x, link, kind)
                if not link[1].item():
                    torch.testing.assert_close(logits, x, atol=0., rtol=0.)
                    dx, = torch.autograd.grad(logits.sum(), x, retain_graph=True)
                    torch.testing.assert_close(dx, torch.ones_like(x))
                if shape == 0. and kind == "floor":
                    grad, = torch.autograd.grad(logits[1], link, retain_graph=True)
                    torch.testing.assert_close(grad[1], -2 * x[1].sinh())
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, (x < 0).float())
                grad = torch.autograd.grad(loss, (x, link))
                self.assertTrue(torch.isfinite(torch.cat(grad).norm()))
                self.assertTrue(torch.isfinite(loss))

    def test_gradient_replay_and_shared_initial_state(self):
        net = worker.exp.base.NoSV("H60", 0, {"mean": [0.]*20, "std": [1.]*20})
        worker.attach(net)
        inputs = FakeInputs()
        inputs.cache = SimpleNamespace(step=5000)
        item = ([3, 1, 2, 4], [0, 1, 3], [2, 3, 0], [1., 0., .5], [.3, .2, .5])
        initial = set()
        for kind in worker.LIMIT:
            values = []
            for limit in (320, 80):
                model = deepcopy(net)
                opt = worker.exp.optimizer(model, "extension")
                self.assertIs(opt.param_groups[-1]["params"][0], model.link)
                self.assertEqual(opt.param_groups[-1]["weight_decay"], 0.)
                step = worker.instrumented_step(dict(objective=kind, offset=5000, steps=2))
                loss, norm = step(model, opt, inputs, item, torch.device("cpu"), limit)
                values.append((loss, norm, torch.cat([p.grad.flatten() for p in model.parameters()])))
                self.assertGreater(float(model.u_head.weight.grad.norm()), 0.)
                self.assertGreater(float(model.link.grad[0].abs()), 0.)
                self.assertTrue(0 <= model.link[1].item() <= worker.LIMIT[kind])
                if kind == "bt":
                    self.assertEqual(model.link.grad[1].item(), 0.)
                else:
                    self.assertGreater(float(model.link.grad[1].abs()), 0.)
                if limit == 320:
                    initial.add(loss)
            torch.testing.assert_close(*values, atol=2e-6, rtol=2e-5)
        self.assertEqual(len(initial), 1)

    def test_archive_prefix_and_extensions_if_available(self):
        archive = worker.p4.RUN_DIR / "htdt/remote/events.npz"
        if not (archive.exists() and (worker.ROOT / "plans/C30/plans.json").exists()):
            self.skipTest("No local event or plan archive")
        self.assertEqual(worker.train.digest(archive), worker.exp.aug.eq.EVENTS)
        start = os.getcwd()
        try:
            os.chdir(archive.parent)
            for arm in ("C30", *worker.ARMS):
                ctx = worker.context(arm, 1)
                if arm == "C30":
                    _, cfg, _ = worker.exp.build(ctx, "A", "warm")
                    self.assertEqual(cfg["initial"], worker.pool.INITIAL[1])
                elif (worker.parent_folder(arm, 1) / "result.json").exists():
                    cfgs = [worker.build(ctx, kind)[1] for kind in worker.LIMIT]
                    for k in ("initial", "schedule", "parent", "steps", "total_views"):
                        self.assertEqual(len({row[k] for row in cfgs}), 1)
                    self.assertTrue(ctx[0].cache.both)
                    self.assertEqual(ctx[0].cache.sigma, 0)
        finally:
            os.chdir(start)


if __name__ == "__main__":
    unittest.main()
