"""CPU checks of the new readouts and their exact microbatch replay."""
import copy
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from scripts import cnn_sv35_du_train as du


class FakeInputs:
    frames = {1: 80, 2: 80, 3: 80, 4: 80}
    standard_time = {1: -1., 2: 0., 3: 1., 4: .2}

    def __init__(self):
        self.x = torch.randn(5, 20, 80, generator=torch.Generator().manual_seed(1))

    def batch(self, ids):
        od = torch.tensor(ids).float()/10
        return self.x[ids], od, torch.ones(len(ids), 40), torch.full((len(ids),), 80)


class Readouts(unittest.TestCase):
    def setUp(self):
        self.inputs = FakeInputs()
        self.ids = [3, 1, 2, 4]
        self.net = du.ext.base.NoSV("H60", 0, {"mean": [0.]*20, "std": [1.]*20})
        self.device = torch.device("cpu")

    def test_standardization(self):
        stats = du.duration_stats({1: 100, 2: 400, 3: 27000}, [1, 2])
        self.assertAlmostEqual(stats["mean"], np.log(2))
        self.assertAlmostEqual(stats["std"], np.log(2))

    def test_initial_alignment_and_gradients(self):
        base = du.train.forward(self.net, self.inputs, self.ids, self.device)
        a, b = [0, 1, 3], [2, 3, 0]
        for variant in du.VARIANTS:
            model = copy.deepcopy(self.net)
            du.attach(model, variant)
            pred = du.features(model, self.inputs, self.ids, self.device)
            torch.testing.assert_close(pred[:, 0], base, atol=0, rtol=0)
            z = du.logits(pred, a, b)
            torch.testing.assert_close(z, base[b]-base[a], atol=0, rtol=0)
            F.softplus(-z).mean().backward()
            if "T" in variant:
                self.assertTrue(model.time_slope.grad.abs() > 0)
            if "U" in variant:
                self.assertTrue(model.u_head.weight.grad.norm() > 0)
            self.assertTrue(model.local.conv1.weight.grad.norm() > 0)
            self.assertFalse(model.local.head._forward_pre_hooks)

    def test_replay(self):
        du.attach(self.net, "TU")
        with torch.no_grad():
            self.net.u_head.weight[0, 5] = .3
            self.net.time_slope.fill_(.15)
        item = (self.ids, [0, 1, 3], [2, 3, 0], [1., 0., 0.], [.3, .2, .5])
        results = []
        for limit in (320, 80):
            model = copy.deepcopy(self.net)
            opt = torch.optim.SGD(model.parameters(), lr=0.)
            loss, norm = du.step(model, opt, self.inputs, item, self.device, limit)
            results.append((loss, norm, torch.cat([p.grad.flatten() for p in model.parameters()])))
        torch.testing.assert_close(results[0], results[1], atol=2e-6, rtol=2e-5)

    def test_symmetric_scale(self):
        pred = torch.tensor([[.2, -.5], [1., .4], [.6, .2]])
        a, b = [0, 1, 0], [1, 2, 2]
        z = du.logits(pred, a, b)
        torch.testing.assert_close(z, -du.logits(pred, b, a))
        self.assertTrue((z.sign() == (pred[b, 0] - pred[a, 0]).sign()).all())


if __name__ == "__main__":
    unittest.main()
