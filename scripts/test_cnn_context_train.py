"""Exercise the paired optimizer, control inputs, resume and scoring on CPU."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_context_train as exp  # noqa: E402


class MiniCache:
    def __init__(self):
        # Both 16 and 60 s readers see the same bank until the 17th second.
        self.frames = {1: 2180, 2: 2360, 3: 2220}
        self.x = torch.randn(3, 20, 2360)
        self.raw = torch.randn(3, 12, 2360)

    def batch(self, ids):
        n = torch.tensor([self.frames[i] for i in ids])
        index = [i-1 for i in ids]
        m = int(n.max())
        t = 2 * torch.arange(m//2)
        p = ((t >= 1800) & (t < n[:, None])).float()
        return self.x[index, :, :m], self.raw[index, :, :m], p, n


class TrainingTest(unittest.TestCase):
    def test_pairing_and_restart(self):
        torch.manual_seed(12)
        device = torch.device("cpu")
        cache = MiniCache()
        base = exp.CNNHistory("A", 0)
        before = exp.state_digest(base.local)
        models, optim, init = exp.branches(0, base, device)
        self.assertTrue(models["G"].history.fixed_query)
        self.assertEqual([m.history.horizon for m in models.values()], [60, 16, 60, 60])
        records = pd.DataFrame(dict(player_id=[1]*3, player_id_base=[1]*3, beatmap_id=[1, 2, 3],
                                    loss=[1., 3., 2.], split=["val"]*3))
        val = exp.train.EvalSet(records, "val")
        item = ([1, 2, 3], np.array([0, 1]), np.array([1, 2]),
                np.array([1., 0.], np.float32), np.array([.5, .5], np.float32))
        config = dict(max_frames=1500, init_sha256=init, steps=2, views=4, seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp.fit(root, config, models, optim, [item]*2, cache, device)
            self.assertEqual(before, exp.state_digest(base.local))
            hashes = {arm: exp.state_digest(m) for arm, m in models.items()}
            self.assertEqual(len(set(hashes.values())), 4)
            resumed, optim, _ = exp.branches(0, base, device)
            exp.fit(root, config, resumed, optim, [item]*2, cache, device)
            self.assertEqual(hashes, {arm: exp.state_digest(m) for arm, m in resumed.items()})
            models = {"A": base, **resumed}
            s1 = exp.validate(models, cache, val, device, 6000)
            cache.raw.zero_()
            s2 = exp.validate(models, cache, val, device, 6000)
            self.assertEqual(s1["C"], s2["C"])
            self.assertNotEqual(s1["E"], s2["E"])
            exp.record(root, config, models, s1, cache, val)
            self.assertTrue(all((root / arm / "result.json").exists() for arm in models))
            with self.assertRaises(ValueError):
                exp.fit(root, dict(config, seed=1), resumed, optim, [item]*2, cache, device)


if __name__ == "__main__":
    unittest.main()
