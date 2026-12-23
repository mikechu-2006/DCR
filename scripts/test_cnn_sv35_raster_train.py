"""Exercise the data adapter through the real optimizer and restart machinery."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import cnn_sv35_raster_train as t
from dcr.cnn_sv35_mirror import mirror_lanes


class PhaseCache:
    def __init__(self):
        self.step = None
        self.seen = []
        self.frames = {1: 60, 2: 100}

    def set_step(self, step):
        self.step = step

    def batch(self, ids):
        self.seen.append((tuple(ids), self.step))
        n = max(self.frames[k] for k in ids)
        x = torch.zeros(len(ids), 20, n)
        p = torch.zeros(len(ids), n // 2)
        for j, k in enumerate(ids):
            x[j, k, :20 + k] = 1
            p[j, 8:10] = 1
        return x, None, p, torch.tensor([self.frames[k] for k in ids])


def pair():
    return ([1, 2], np.array([0]), np.array([1]), np.array([1.], np.float32),
            np.array([1.], np.float32))


class InterventionTests(unittest.TestCase):
    def test_warm_to_joint_and_replayed_batches(self):
        cache = PhaseCache()
        inputs = t.job.rf.old.Inputs(cache, {1: -1., 2: 1.})
        stats = dict(mean=[0.] * 20, std=[1.] * 20)
        ctx = (inputs, None, None, [pair() for _ in range(6)], stats,
               dict(seed=0, mirror=True, code="111"))
        rates = t.train.multiplier
        with (tempfile.TemporaryDirectory() as d,
              patch.object(t.base, "schedules", return_value=(((2, 2), (6, 6)),))):
            folder = Path(d)
            model, cfg, warm_plan = t.build(ctx, "warm")
            with t.schedule(cache, warm_plan, cfg):
                self.assertAlmostEqual(t.train.multiplier(1, 2), .1)
            torch.save(dict(config=cfg, model=model.state_dict()), folder / "final.pt")
            t.train.dump(folder / "result.json",
                         dict(config=cfg, files={"final.pt": t.train.digest(folder / "final.pt")}))
            joint, cfg2, plan = t.build(ctx, "joint", (folder, cfg))
            opt = t.train.optimizer_for(joint, "joint")
            # Resume at the third joint batch. Force split forward and gradient replay.
            with t.schedule(cache, plan, cfg2):
                self.assertAlmostEqual(t.train.multiplier(3, 4), .01)
                loss, norm = t.train.train_step(joint, opt, inputs, plan[2], torch.device("cpu"), 100)
                self.assertTrue(np.isfinite(loss + norm))
                self.assertEqual(cache.seen, [((1,), 4), ((2,), 4)] * 2)
                self.assertIsNone(cache.step)
            self.assertIs(rates, t.train.multiplier)
            x, od, p, lengths = inputs.batch([1, 2])
            with torch.no_grad():
                y = joint(x, od, p, lengths)
                self.assertTrue(torch.equal(y, joint(mirror_lanes(x), od, p, lengths)))

    def test_reset_on_failure(self):
        cache, plan = PhaseCache(), [pair()]
        with patch.object(t.train, "train_step", side_effect=RuntimeError("interrupted")):
            with t.schedule(cache, plan, dict(offset=42, stage="joint")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    t.train.train_step(None, None, None, plan[0], None, 0)
                self.assertIsNone(cache.step)
