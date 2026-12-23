"""Continuity and matched-budget checks for the HA long cosine trial."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scripts.cnn_sv35_augment_long_summary import analyze, optimizer_report, rate
from scripts.test_cnn_sv35_augment_extension_summary import synthetic


class LongCosineTest(unittest.TestCase):
    def test_rate_budget(self):
        n = 3554
        short, long = (np.array([rate("joint", "lower", i, m) for i in range(m)]) for m in (n, 2*n))
        self.assertAlmostEqual(2 * short.sum(), long.sum())
        self.assertEqual(long.argmax() + 1, 355)
        self.assertTrue(np.all(np.diff(long[long.argmax():]) < 0))
        self.assertAlmostEqual(short[-1], .01)
        self.assertAlmostEqual(long[-1], .01)
        self.assertGreater(long[n-1], .58)

    def test_detect_midpoint_reset(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            cfg = {"steps": 7108}
            (path / "config.json").write_text(json.dumps(cfg))
            group = dict(lr=1e-6, base_lr=1e-4)
            state = {"step": torch.tensor(7108.)}
            cp = dict(config=cfg, model={"w": torch.ones(2)}, step=7108,
                      optimizer=dict(param_groups=[group], state={0: state}))
            torch.save(cp, path / "latest.pt")
            torch.save(dict(model=cp["model"]), path / "final.pt")
            self.assertEqual(optimizer_report(path, True)["step"], 7108)
            state["step"] = torch.tensor(3554.)
            torch.save(cp, path / "latest.pt")
            with self.assertRaisesRegex(ValueError, "AdamW"):
                optimizer_report(path, True)

    def test_pair_only_common_late_checkpoints(self):
        cv, _ = synthetic()
        points, losses = {}, {}
        for arm, nlls in (("restart", {30: .52, 60: .52, 62: .50, 70: .49}),
                          ("long", {30: .52, 60: .51, 62: .49})):
            points[arm] = {}
            for t, v in nlls.items():
                points[arm][str(t)] = dict(nll=v, train_probe={"loss": v}, provisional=False)
                losses[f"{arm}@{t}"] = np.full(len(cv.val.y), v)
        result = analyze(cv, points, losses)
        late = result["late_mean"]["paired"]
        self.assertFalse(result["complete"])
        self.assertEqual(late["budgets"], [60, 62])
        self.assertAlmostEqual(late["delta"], -.01)
        self.assertAlmostEqual(late["train_probe_delta"], -.01)


if __name__ == "__main__":
    unittest.main()
