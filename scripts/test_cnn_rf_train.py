"""Regression tests for 15-channel selection, paired starts, and the two training stages."""
from __future__ import annotations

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
from dcr.cnn_dan import DanCNN  # noqa: E402
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from scripts import cnn_rf_train as rf  # noqa: E402

STATS = {"mean": [0.] * 20, "std": [1.] * 20}


class Tiny:
    frames = {1: 91, 2: 119, 3: 100}

    def __init__(self):
        self.x = torch.randn(3, 20, 120, generator=torch.Generator().manual_seed(87))
        self.od = torch.tensor([.5, -.4, .99])

    def batch(self, ids):
        idx = [i-1 for i in ids]
        lengths = torch.tensor([self.frames[i] for i in ids])
        mass = (torch.arange(60)*2 < lengths[:, None]).float()
        return self.x[idx], self.od[idx], mass, lengths


class TrainerTest(unittest.TestCase):
    def test_fields_and_paths(self):
        x, od, mass, n = Tiny().batch([1, 2, 3])
        s = rf.ReceptiveCNN("S", 1)
        old = DanCNN(2, "no_tempo", seed=1)
        y, info = s(x, od, mass, n, return_details=True)
        before = old(x[:, :19], od, mass, n, return_details=True)
        torch.testing.assert_close(info["r"], before[1]["r"], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(y, before[0])
        changed = x.clone()
        changed[:, 12:17] += 10.
        changed[:, 19] -= 8.
        torch.testing.assert_close(s(changed, od, mass, n), y, rtol=0, atol=0)
        y.sum().backward()
        self.assertGreater(s.local.conv1.weight.grad[:, 14].abs().sum(), 0.)
        starts = set()
        for arm, width in zip(rf.ARMS, (517, 1601, 6001, 12001, 1601, 1601, 6001, 6001), strict=True):
            m = rf.ReceptiveCNN(arm, 1, STATS)
            starts.add(rf.old.state_digest(m.local))
            self.assertEqual(m.field, width)
            self.assertEqual(sum(p.numel() for p in m.parameters()), 578273 if arm in rf.RADII else 503489)
            self.assertEqual(m.local.conv1.in_channels, 15)
            if arm not in rf.RADII:
                offsets = set(range(-6, 7))
                for block in m.local.blocks:
                    d = 2 * block.temporal.dilation[0]
                    offsets = {i+j for i in offsets for j in (-d, 0, d)}
                self.assertEqual(offsets, set(range(-(width//2), width//2+1)))
            else:
                self.assertTrue(torch.equal(m(x, od, mass, n), y))
                with torch.no_grad():
                    m.attention.out.weight.fill_(.01)
                raw_changed = m(changed, od, mass, n)
                normal = m(x, od, mass, n)
                self.assertEqual(torch.equal(raw_changed, normal), arm.startswith("H"))
                if arm.startswith("R"):
                    torch.testing.assert_close(raw_changed, m(x, od, mass, n, raw_override=changed))
        self.assertEqual(len(starts), 1)

    def test_warm_joint_and_resume(self):
        cache = Tiny()
        val = EvalSet(pd.DataFrame(dict(player_id=[1, 1, 1], player_id_base=1, beatmap_id=[1, 2, 3],
                                        split="val", loss=np.log([.02, .035, .06]))), "val")
        row = ([1, 2, 3], np.array([0, 1]), np.array([1, 2]), np.ones(2, np.float32),
               np.array([.5, .5], dtype=np.float32))
        cfg = dict(seed=0, init_sha256=rf.old.state_digest(rf.ReceptiveCNN("S", 0).local))
        ctx = cache, val, rf.target_set(val), [row]*4, STATS, cfg
        with tempfile.TemporaryDirectory() as tmp, patch.object(rf, "OUTPUT", Path(tmp)), \
                patch.object(rf.data, "SCHEDULES", (((2, 4), (4, 8)),)):
            for arm, stage in (("S", "warm"), ("S", "joint"), ("R60", "joint")):
                directory = Path(tmp) / "0" / arm
                if stage == "warm":
                    directory = directory / "warm"
                directory.mkdir(exist_ok=True, parents=True)
                rf.fit(directory, ctx, arm, stage, torch.device("cpu"))
                result = json.loads((directory/"result.json").read_text())
                self.assertEqual(result["probes"][-1]["views"], result["views"])
                if stage == "joint":
                    self.assertEqual(result["warm_loss"], result["probes"][0]["loss"])
                rf.fit(directory, ctx, arm, stage, torch.device("cpu"))
                (directory/"result.json").rename(directory/"first.json")
                rf.fit(directory, ctx, arm, stage, torch.device("cpu"))
                rerun = json.loads((directory/"result.json").read_text())
                self.assertEqual(result["dan"], rerun["dan"])


if __name__ == "__main__":
    unittest.main()
