"""Joint checks of the 19-channel trainer, replay and train-only BT comparison."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_performance_train as exp  # noqa: E402
from scripts.test_cnn19_train import Tiny  # noqa: E402


class TrainerTest(unittest.TestCase):
    def setUp(self):
        self.cache = exp.NotesTimingSV(Tiny())
        self.device = torch.device("cpu")
        # Both groups play the same three charts with different ACC.
        self.rows = pd.DataFrame(dict(split=["train"]*6, player_id=[1, 1, 1, 2, 2, 2],
                                      beatmap_id=[1, 2, 3]*2, loss=np.log([.01, .02, .08, .02, .03, .06])))
        plan, obs = exp.sampler.sample_plan(self.rows, 7, budget=1)
        self.entry = plan[0], obs[0]
        self.cfg = dict(seed=0, max_frames=1000, steps=1, views=len(self.entry[0][1]),
                        init_sha256=exp.state_digest(exp.CNN19("A", 0, scale=exp.BT_SCALE)))

    def test_all_arms_microbatch_replay(self):
        for arm in exp.ARMS:
            models, losses = [], []
            for limit in (1000, 150):
                cfg = exp.arm_config(dict(self.cfg, max_frames=limit), arm)
                model = exp.CNN19("A", 0, scale=exp.BT_SCALE)
                opt = torch.optim.SGD(model.parameters(), lr=.01)
                loss, norm = exp.train_one(model, opt, self.cache, self.entry, self.device, cfg)
                self.assertTrue(np.isfinite(norm + loss) and norm > 0)
                models.append(model)
                losses.append(loss)
            self.assertAlmostEqual(*losses, places=6, msg=arm)
            for p, q in zip(models[0].parameters(), models[1].parameters(), strict=True):
                torch.testing.assert_close(p, q, rtol=1e-5, atol=2e-6)

    def test_bt_conversion_known_relation(self):
        for power in (1, 2):
            # Error^(1/p) is affine in the chart score plus a player-only offset.
            tr = self.rows.assign(loss=power*np.log([.02,.04,.06,.03,.05,.07]))
            va = tr.assign(beatmap_id=[4,5,6]*2, player_id=tr.player_id+2, split="val")
            result = exp.calibrated_scalar(tr, {1:1., 2:2., 3:3.}, va, {4:3., 5:4., 6:5.}, power)
            self.assertAlmostEqual(result["scale"], .02)
            self.assertLess(result["loo_mae_pp"], 1e-10)
            altered = va.assign(loss=va.loss-.2)
            alt = exp.calibrated_scalar(tr, {1:1., 2:2., 3:3.}, altered, {4:3., 5:4., 6:5.}, power)
            self.assertEqual(result["scale"], alt["scale"])

    def test_resume_and_integrity(self):
        ctx = self.cache, self.rows, None, [self.entry], self.cfg
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            output = dict(nll=.5, loo_mae_pp=1.), pd.DataFrame({"score":[1.]})
            with patch.object(exp, "validate", return_value=output) as validation:
                exp.fit(folder, ctx, "D", self.device)
                before = json.loads((folder/"result.json").read_text())
                exp.fit(folder, ctx, "D", self.device)
                self.assertEqual(validation.call_count, 1)
                (folder/"result.json").unlink()
                exp.fit(folder, ctx, "D", self.device)
                after = json.loads((folder/"result.json").read_text())
                self.assertEqual(before["config"], after["config"])
                self.assertEqual(len((folder/"events.jsonl").read_text().splitlines()), 1)
                (folder/"val_scores.csv").write_text("corrupt")
                with self.assertRaises(ValueError):
                    exp.fit(folder, ctx, "D", self.device)


if __name__ == "__main__":
    unittest.main()
