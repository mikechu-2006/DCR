"""Small CPU train/eval and normalization checks for the P4 ablations."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_input_train as exp  # noqa: E402
from dcr.cnn_history_eval import EvalSet  # noqa: E402


class Tiny:
    frames = {1: 100, 2: 120, 3: 140}

    def batch(self, ids):
        x = torch.randn(len(ids), 20, 140, generator=torch.Generator().manual_seed(4))
        lengths = torch.tensor([self.frames[i] for i in ids])
        p = (torch.arange(70) * 2 < lengths[:, None]).float()
        return x, None, p, lengths


class InputTrainingTests(unittest.TestCase):
    def test_od_train_charts_only(self):
        table = pd.DataFrame(dict(beatmap_id=[1, 2, 3], split=["train", "train", "val"],
                                  od=[0., 8., 10.], checksum=["a", "b", "c"])).set_index("beatmap_id")
        rows = table.loc[[1, 2, 2, 2, 3]].reset_index()[["beatmap_id", "split"]]
        z, meta = exp.standardize(table, rows, table)
        self.assertEqual(meta["mean"], 4.)
        self.assertEqual(meta["std"], 4.)
        self.assertEqual(z, {1: -1., 2: 1., 3: 1.5})
        table.loc[3, "od"] = 1
        self.assertEqual(exp.standardize(table, rows, table)[1], meta)
        with self.assertRaises(ValueError):
            exp.standardize(table, rows, table.assign(checksum="wrong"))

    def test_fit_and_replay(self):
        model = exp.cnn_input.InputCNN("full", 0)
        inputs = exp.Inputs(Tiny(), {1: -1., 2: .1, 3: .6})
        records = pd.DataFrame(dict(player_id=[1]*3, player_id_base=[1]*3, beatmap_id=[1, 2, 3],
                                    loss=[1., 2., 3.], split=["val"]*3))
        val = EvalSet(records, "val")
        item = ([1, 2, 3], np.array([0, 1]), np.array([1, 2]),
                np.array([1., 1.], np.float32), np.array([.5, .5], np.float32))
        cfg = dict(seed=0, init_sha256=exp.state_digest(model), steps=2, views=4, max_frames=160)
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("full", "od_input", "od_head", "od_both", "no_scroll_kiai"):
                path = Path(tmp)/name
                args = path, name, inputs, val, [item]*2, cfg, torch.device("cpu")
                exp.fit(*args)
                r = json.loads((path/"result.json").read_text())
                self.assertEqual(r["od_slope"] != 0, name in ("od_both", "od_head"))
                self.assertEqual(r["val_scores_sha256"], exp.train.digest(path/"val_scores.csv"))
                exp.fit(*args)
                with self.assertRaises(ValueError):
                    exp.fit(*args[:-2], dict(cfg, views=3), args[-1])


if __name__ == "__main__":
    unittest.main()
