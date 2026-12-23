"""Check the Kiai-free model against the earlier masked ablation."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history import square_threshold  # noqa: E402
from dcr.cnn_input import InputCNN  # noqa: E402
from scripts import cnn19_train as new  # noqa: E402
from scripts.cnn_input_threshold import GRID, roots  # noqa: E402
from scripts.test_cnn_input_train import Tiny as Synthetic  # noqa: E402


class Tiny(Synthetic):
    """A chart has the same raster in a singleton or mixed batch."""

    def batch(self, ids):
        x, _, p, n = super().batch([1, 2, 3])
        idx = [i - 1 for i in ids]
        return x[idx], None, p[idx], n[idx]


class CNN19Test(unittest.TestCase):
    def test_no_kiai_and_matching_initialization(self):
        old = InputCNN("no_kiai", seed=1)
        current = new.CNN19("A", 1, scale=.1)
        self.assertEqual(current.local.conv1.in_channels, 19)
        x, _, p, n = Tiny().batch([1, 2, 3])
        batch = new.NotesTimingSV(Tiny()).batch([1, 2, 3])
        torch.testing.assert_close(batch[0], x[:, :19])
        self.assertIsNone(batch[1])
        self.assertEqual(batch[0].size(1), 19)
        x[:, 19] = 500
        ref = old(x, torch.tensor([1., 2., 3.]), p, n)
        y = current(*batch)
        torch.testing.assert_close(y, ref, rtol=2e-5, atol=2e-5)
        with self.assertRaises(ValueError):
            current(x, None, p, n)
        for v in (y, ref):
            (v[1] - v[0]).backward()
        torch.testing.assert_close(current.local.conv1.weight.grad, old.local.conv1.weight.grad[:, :19],
                                   atol=3e-5, rtol=3e-5)

    def test_grid_matches_training_root(self):
        p = torch.tensor([[0., 2., 1., 3., 4., 1., 1.]], dtype=torch.float64)
        r = torch.tensor([[8., 1., 1., 1., .2, .3, -2.]], dtype=torch.float64)
        values = roots(r[p > 0].numpy(), p[p > 0].numpy(), grid=GRID)
        for name, (_, scale) in GRID.items():
            d = square_threshold(r, p, delta=scale**2)[0].item()
            self.assertAlmostEqual(d, values[name], places=9)

    def test_train_step_and_readout(self):
        model = new.CNN19("A", 2, scale=.35)
        optim = new.train.optimizer_for(model, "warm")
        cache = new.NotesTimingSV(Tiny())
        device = torch.device("cpu")
        ids = [1, 2, 3]
        item = (ids, np.array([0, 1]), np.array([1, 2]), np.ones(2, np.float32),
                np.full(2, .5, dtype=np.float32))
        loss, norm = new.train.train_step(model, optim, cache, item, device, 160)
        self.assertTrue(np.isfinite(loss + norm))
        self.assertGreater(norm, 0.)
        with tempfile.TemporaryDirectory() as tmp:
            scores, diag = new.pool.predict(model, cache, SimpleNamespace(ids=ids), device, 160,
                                             Path(tmp) / "val.csv")
        self.assertEqual(diag["pool"], "p2_0.35")
        x, _, p, n = cache.batch(ids)
        expected = square_threshold(model.local(x, n)[1], p, delta=.35**2)[0]
        torch.testing.assert_close(torch.tensor([scores[i] for i in ids]), expected, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
