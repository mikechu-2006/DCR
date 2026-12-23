"""End-to-end CPU smoke checks for the 96.5% ablation trainer."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from scripts import cnn_dan_train as exp  # noqa: E402


class Tiny:
    frames = {1: 100, 2: 120, 3: 140}

    def __init__(self):
        self.x = torch.randn(3, 20, 140, generator=torch.Generator().manual_seed(19))
        self.x[:, 19] = float("nan")  # Ensure no Kiai is ever fed to the model.

    def batch(self, ids):
        lengths = torch.tensor([self.frames[i] for i in ids])
        p = (2 * torch.arange(70) < lengths[:, None]).float()
        return self.x[[i-1 for i in ids]], None, p, lengths


class DanTrainTest(unittest.TestCase):
    def test_replay_resume_and_two_readouts(self):
        cache = exp.Inputs(Tiny(), {1: -1., 2: .3, 3: .9})
        self.assertTrue(torch.isfinite(cache.batch([1, 3])[0]).all())
        val = EvalSet(pd.DataFrame(dict(player_id=[1, 1, 1], player_id_base=7, beatmap_id=[1, 2, 3],
                                        loss=np.log([.02, .04, .05]), split="val")), "val")
        dan = exp.target_set(val)
        self.assertEqual(len(dan.y), 2)
        item = ([1, 2, 3], np.array([0, 1]), np.array([1, 2]),
                np.ones(2, np.float32), np.array([.5, .5], np.float32))
        cfg = dict(seed=1, init_sha256=exp.old.state_digest(exp.DanCNN(2, "base", 1)),
                   steps=2, views=4, max_frames=160, target=exp.TARGET)
        ctx = cache, val, dan, [item, item], cfg
        with tempfile.TemporaryDirectory() as tmp:
            for k, arm in [(2, "od_input"), (2, "od_head"), (2, "no_tempo")]:
                folder = Path(tmp) / arm
                folder.mkdir()
                args = folder, k, arm, ctx, torch.device("cpu")
                exp.fit(*args, check_only=True)
                self.assertFalse(list(folder.iterdir()))
                exp.fit(*args)
                row = json.loads((folder/"result.json").read_text())
                self.assertEqual(row["scale"], exp.SCALES[k])
                self.assertEqual(row["od_slope"] != 0., arm == "od_head")
                table = pd.read_csv(folder/"val_scores.csv", float_precision="round_trip")
                for name, dataset in (("dan", dan), ("validation", val)):
                    self.assertEqual(row[name], dataset.evaluate(table.set_index("beatmap_id").score.to_dict()))
                exp.fit(*args)
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    exp.fit(folder, k, "base", ctx, torch.device("cpu"))
                with (folder/"val_scores.csv").open("a") as f:
                    f.write("\n")
                with self.assertRaisesRegex(ValueError, "Invalid completed"):
                    exp.fit(*args)


if __name__ == "__main__":
    unittest.main()
