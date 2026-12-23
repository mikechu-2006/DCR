"""Check packed tokens and paired optimizer independence on small synthetic charts."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_od_local_train as run  # noqa: E402
from scripts.test_cnn_rf_train import Tiny  # noqa: E402


class Sparse(Tiny):
    def batch(self, ids):
        x, z, mass, lengths = super().batch(ids)
        mass[:, ::3] = 0
        mass[:, 2::7] *= 3
        return x, z*3, mass, lengths


class LocalTrainTest(unittest.TestCase):
    def setUp(self):
        self.cache = Sparse()
        self.model = run.source.ODHead("S", 1).eval().requires_grad_(False)
        self.model.od_slope.fill_(.046)
        self.arms = torch.nn.ModuleDict({a: run.heads.SensitivityHead(a, .046) for a in run.ARMS})
        self.ids = [1, 2, 3]
        self.encoded = run.encode(self.model, self.cache, self.ids, torch.device("cpu"))

    def test_packed_replay(self):
        x, z, mass, n = self.cache.batch(self.ids)
        previous = self.model(x, z, mass, n)
        report = run.verify_initial(self.arms, self.encoded, SimpleNamespace(ids=self.ids), self.cache.frames,
                                    pd.Series(previous.numpy(), index=self.ids))
        self.assertLess(report["max_replay_error"], 2e-6)
        self.assertEqual(report["max_arm_spread"], 0)
        self.assertEqual(sum(len(v) for v in self.encoded[0].values()), mass.count_nonzero().item())
        local = torch.cat((x[:, :12], x[:, 17:19], torch.zeros_like(x[:, :1])), 1)
        h, r = self.model.local(local, n)
        for a, model in self.arms.items():
            with torch.no_grad():
                if hasattr(model, "v"):
                    model.v.copy_(torch.linspace(-.3, .3, 96))
                if a in ("D", "E"):
                    model.alpha.copy_(torch.tensor([.03, .1, .001, .05]))
            other = deepcopy(model)
            y = model(h, r, mass, z)
            yp = other(*run.batch(self.encoded, self.ids))
            torch.testing.assert_close(y, yp)
            y.sum().backward()
            yp.sum().backward()
            for left, right in zip(model.parameters(), other.parameters(), strict=True):
                torch.testing.assert_close(left.grad, right.grad, rtol=1e-4, atol=2e-6)
        run.predictions(self.arms, self.encoded, self.ids, self.cache.frames, check=True)

    def test_shared_batches_independent_steps(self):
        item = self.ids, np.array([0, 2]), np.array([1, 1]), np.array([.5, 1.], np.float32), np.full(2, .5, np.float32)
        independent = [torch.nn.ModuleDict({a: deepcopy(m)}) for a, m in self.arms.items()]
        groups = [self.arms, *independent]
        optimizers = [run.train.optimizer_for(g, "warm") for g in groups]
        for step in range(1, 5):
            for g, opt in zip(groups, optimizers, strict=True):
                run.update(g, opt, self.encoded, item, step, 4)
            for group in independent:
                for key, value in group.state_dict().items():
                    torch.testing.assert_close(self.arms.state_dict()[key], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
