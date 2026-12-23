"""Synthetic checks of the readout-only OD intervention and paired training."""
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
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from scripts import cnn_rf_od_head as head, cnn_rf_train as rf  # noqa: E402
from scripts.test_cnn_rf_train import Tiny, STATS  # noqa: E402
from scripts import test_cnn_rf_summary as fixtures  # noqa: E402


class ODHeadTest(unittest.TestCase):
    def test_plane_and_shift(self):
        x, od, mass, n = Tiny().batch([1, 2, 3])
        model = head.ODHead("S", 0)
        ref = rf.ReceptiveCNN("S", 0)
        self.assertEqual(rf.old.state_digest(model.local), rf.old.state_digest(ref.local))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 503490)
        with torch.no_grad():
            model.local.conv1.weight[:, 14].fill_(.1)
            model.od_slope.fill_(.25)
        seen = []
        with model.local.conv1.register_forward_pre_hook(lambda layer, args: seen.append(args[0])):
            d, info = model(x, od, mass, n, return_details=True)
        self.assertFalse(seen[0][:, 14].count_nonzero())
        orig, no_od = ref(x, od * 0., mass, n, return_details=True)
        torch.testing.assert_close(d, orig + od*.25)
        torch.testing.assert_close(info["r"], no_od["r"], rtol=0, atol=0)
        (d[1]-d[0]).backward()
        torch.testing.assert_close(model.od_slope.grad, od[1]-od[0])
        self.assertFalse(model.local.conv1.weight.grad[:, 14].count_nonzero())
        self.assertTrue(model.local.head.weight.grad.count_nonzero())
        model.zero_grad()
        same = model(x, od[0].expand_as(od), mass, n)
        (same[0]-same[1]).backward()
        self.assertEqual(model.od_slope.grad.item(), 0.)

    def test_resumable_joint_fit(self):
        cache = Tiny()
        val = EvalSet(pd.DataFrame(dict(player_id=[1, 1, 1], player_id_base=1, beatmap_id=[1, 2, 3],
                                        split="val", loss=np.log([.02, .035, .06]))), "val")
        item = ([1, 2, 3], np.array([0, 1]), np.array([1, 2]), np.ones(2, np.float32),
                np.array([.5, .5], dtype=np.float32))
        base = rf.ReceptiveCNN
        cfg = dict(seed=0, init_sha256=rf.old.state_digest(base("S", 0).local))
        ctx = cache, val, rf.target_set(val), [item]*2, STATS, cfg
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp, patch.object(rf.data, "SCHEDULES", (((2, 4), (4, 8)),)):
            folder = Path(tmp)
            initial = rf.probe(base("S", 0), cache, ctx[3], device, 0, 0)
            result = head.fit_head(ctx, device, folder)
            self.assertNotEqual(result["od_slope"], 0.)
            self.assertEqual(result["probes"][0], initial)
            self.assertEqual(result["od_input"], "head")
            self.assertEqual(result["parameters"], 503490)
            self.assertIs(rf.ReceptiveCNN, base)
            self.assertEqual(result, head.fit_head(ctx, device, folder))
            (folder / "result.json").rename(folder / "old.json")
            resumed = head.fit_head(ctx, device, folder)
            self.assertEqual(result["od_slope"], resumed["od_slope"])
            self.assertEqual(result["dan"], resumed["dan"])
            (folder / "result.json").write_text(json.dumps(dict(resumed, od_slope=0.)))
            with self.assertRaisesRegex(ValueError, "Invalid OD"):
                head.fit_head(ctx, device, folder)
            self.assertIs(rf.ReceptiveCNN, base)


    def test_paired_summary(self):
        setup = fixtures.RFSummaryTest()
        self.addCleanup(setup.doCleanups)
        setup.setUp()
        setup.mock(rf, "OUTPUT", setup.root)
        setup.mock(head, "OUTPUT", setup.root / "od_head")
        setup.mock(head.report.old, "OUTPUT", setup.archived)
        setup.mock(rf.old, "OD_TABLE", setup.od)
        setup.mock(rf.old, "OD_DIGEST", rf.train.digest(setup.od))
        setup.mock(rf, "development_rows", lambda: setup.val.rows)
        for seed in range(3):
            setup.write(seed, "S", "warm")
            s = setup.root / str(seed) / "S" / "warm"
            row = json.loads((s / "result.json").read_text())
            reference = {k: v for k, v in row.items() if k not in
                         {"dan", "validation", "probes", "checkpoint_sha256", "val_scores_sha256"}}
            reference["scaler"].update(mean=7., std=1.)
            for path, cfg in [(s, reference),
                              (head.OUTPUT / str(seed), head.head_config(reference)),
                              (rf.OUTPUT / "od_control" / str(seed),
                               dict(reference, od_input="zero", control_sha256="fixture"))]:
                path.mkdir(parents=True, exist_ok=True)
                weights = {"local.conv1.weight": torch.zeros((64, 15, 5))}
                if cfg.get("od_input") == "head":
                    weights["od_slope"] = torch.tensor(.1)
                torch.save(dict(model=weights, config=cfg), path / "final.pt")
                rf.train.dump(path / "config.json", cfg)
                (path / "val_scores.csv").write_bytes((s / "val_scores.csv").read_bytes())
                rf.train.dump(path / "result.json", dict(row, **cfg, checkpoint_sha256=rf.train.digest(path/"final.pt")))
        result = head.summarize()
        for readout in result["readouts"].values():
            groups = readout["groups"]
            self.assertEqual(groups["overall"]["head-zero_od"]["mean"], 0.)
            self.assertAlmostEqual(groups["same_od"]["head-stripped"]["mean"], 0.)
            self.assertNotIn("head-no_tempo", groups["overall"])
            self.assertGreater(groups["different_od"]["head-stripped"]["accounts"], 0)


if __name__ == "__main__":
    unittest.main()
