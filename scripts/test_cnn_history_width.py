#!/usr/bin/env python3
"""Synthetic CPU regression checks for the local-only width comparison."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_history_width as width  # noqa: E402
from dcr import cnn_history_train as train  # noqa: E402
from dcr.cnn_history import CNNHistory  # noqa: E402


class ToyCache:
    frames = {11: 35, 22: 40}

    def __init__(self):
        self.x = torch.randn(2, 20, 40, generator=torch.Generator().manual_seed(7))

    def batch(self, ids):
        assert ids == [11, 22]
        p = torch.ones(2, 20)
        p[0, 18:] = 0
        return self.x, None, p, torch.tensor([35, 40])


class ToyValidation:
    ids = [11, 22]

    def evaluate(self, scores):
        return {"nll": float(np.logaddexp(0., scores[11] - scores[22]))}


class WidthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_initialization_and_receptive_field(self):
        for w, count in ((64, 247425), (96, 505089), (144, 1075905)):
            rng = torch.get_rng_state()
            model = width.WidthA("A", 2, width=w)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            self.assertEqual(model.local.conv1.out_channels, 64)
            self.assertEqual(model.local.conv2.out_channels, 64)
            self.assertEqual(model.local.conv3.out_channels, w)
            self.assertIsNone(model.history)
            if w == 96:
                baseline = CNNHistory("A", 2)
                self.assertEqual(model.state_dict().keys(), baseline.state_dict().keys())
                for name, p in model.state_dict().items():
                    self.assertTrue(torch.equal(p, baseline.state_dict()[name]), name)
            x = torch.randn(1, 20, 560, requires_grad=True)
            _, d = model.local(x, torch.tensor([560]))
            d[0, 140].backward()
            nz = x.grad.abs().sum(1)[0].nonzero().flatten()
            self.assertEqual((int(nz.min()), int(nz.max())), (280 - 258, 280 + 258))

    def test_warm_resume_joint_and_reference(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            seen = np.arange(7) * 50000
            item = ([11, 22], np.array([0]), np.array([1]), np.ones(1, np.float32),
                    np.ones(1, np.float32))
            ctx = (ToyCache(), [item] * 6, seen, torch.device("cpu"), ToyValidation(),
                   {"schedule_sha256": "fixed"})

            def options(w, stage):
                return argparse.Namespace(
                    width=w, seed=0, stage=stage, device="cpu", max_frames=480000,
                    query_chunk=512, baseline_dir=root, run_dir=root / "explore",
                )

            def synthetic_run(opts):
                if opts.stage in ("warm", "all"):
                    train.train_stage(opts, ctx, "warm", "A")
                if opts.stage in ("joint", "all"):
                    train.train_stage(opts, ctx, "joint", "A")

            base = options(96, "all")
            base.run_dir = root
            synthetic_run(base)
            base_file = root / "0/warm/A/final.pt"
            old = train.digest(base_file)
            with patch.object(train, "run", synthetic_run):
                with patch.object(train, "train_step", side_effect=AssertionError("reference retrained")):
                    width.run(options(96, "joint"))
                self.assertEqual(train.digest(base_file), old)
                original = train.train_step
                calls = []

                def interrupt(*args, **kwargs):
                    if calls:
                        raise RuntimeError("interrupted")
                    calls.append(True)
                    return original(*args, **kwargs)

                with patch.object(train, "train_step", interrupt), self.assertRaisesRegex(
                        RuntimeError, "interrupted"):
                    width.run(options(64, "warm"))
                width.run(options(64, "warm"))
                width.run(options(64, "joint"))
                with patch.object(train, "train_step", side_effect=AssertionError("already complete")):
                    width.run(options(64, "all"))
                self.assertIs(train.CNNHistory, CNNHistory)
                for stage, step in (("warm", 2), ("joint", 6)):
                    dest = root / "explore/width64/0" / stage / "A"
                    report = json.loads((dest / "width_val.json").read_text())
                    self.assertAlmostEqual(report["delta_nll"],
                                           report["model"]["val"]["nll"] - report["baseline"]["val"]["nll"])
                    ckpt = torch.load(dest / "final.pt", map_location="cpu", weights_only=True)
                    self.assertEqual(ckpt["step"], step)
                    self.assertEqual(ckpt["config"]["width"], 64)
                    self.assertEqual(ckpt["config"]["schedule_sha256"], "fixed")
                    self.assertEqual(ckpt["model"]["local.head.weight"].shape, (1, 64))
                    self.assertTrue((dest / "val_scores.csv").exists())
                self.assertFalse(list(root.rglob("test_scores.csv")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
