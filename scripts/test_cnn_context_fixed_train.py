"""Check the fixed-query controls, resumed updates, and same-batch G60 rescore."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_context_fixed_train as fixed  # noqa: E402
from scripts.test_cnn_context_train import MiniCache  # noqa: E402


class FixedTest(unittest.TestCase):
    def test_controls_and_resume(self):
        device = torch.device("cpu")
        torch.manual_seed(12)
        cache = MiniCache()
        base = fixed.first.CNNHistory("A", 0)
        local_hash = fixed.first.state_digest(base.local)
        old, _, original = fixed.first.branches(0, base, device)
        models, opts, init = fixed.branches(0, base, device)
        self.assertEqual(original, init)
        self.assertTrue(all(m.history.fixed_query for m in models.values()))
        self.assertEqual([m.history.horizon for m in models.values()], [60, 16])
        records = pd.DataFrame(dict(player_id=[1]*3, player_id_base=[1]*3, beatmap_id=[1, 2, 3],
                                    loss=[1., 3., 2.], split=["val"]*3))
        val = fixed.train.EvalSet(records, "val")
        item = ([1, 2, 3], np.array([0, 1]), np.array([1, 2]),
                np.array([1., 0.], np.float32), np.array([.5, .5], np.float32))
        cfg = dict(max_frames=1500, init_sha256=init, steps=3, views=6, seed=0,
                   reference_checkpoint_sha256="reference")
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            fixed.fit(root, cfg, models, opts, [item]*3, cache, device)
            self.assertEqual(local_hash, fixed.first.state_digest(base.local))
            saved = {k: fixed.first.state_digest(m) for k, m in models.items()}
            self.assertNotEqual(saved["G0"], saved["G16"])
            again, opts, _ = fixed.branches(0, base, device)
            fixed.fit(root, cfg, again, opts, [item]*3, cache, device)
            self.assertEqual(saved, {k: fixed.first.state_digest(m) for k, m in again.items()})
            with self.assertRaises(ValueError):
                fixed.fit(root, dict(cfg, seed=1), again, opts, [item]*3, cache, device)
            g = old["G"]
            all_models = {"A": base, **again, "G60": g}
            before = fixed.first.validate(all_models, cache, val, device, 6000)
            fixed.record(root, cfg, base, again, before, cache, val)
            self.assertEqual(json.loads((root/"G60/result.json").read_text())["checkpoint_sha256"],
                             "reference")
            self.assertFalse((root/"G60/final.pt").exists())
            self.assertTrue(all((root/a/"val_scores.csv").exists() for a in all_models))
            cache.raw.zero_()
            after = fixed.first.validate(all_models, cache, val, device, 6000)
            self.assertEqual(before["G0"], after["G0"])
            self.assertNotEqual(before["G16"], after["G16"])


if __name__ == "__main__":
    unittest.main()
