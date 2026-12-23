"""Regression tests for the native M model trained without SV."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts import cnn_sv_m_train as sv

rf = sv.rf


class NoSVMTests(unittest.TestCase):
    def test_identical_initialization(self):
        for seed in range(3):
            original = rf.ReceptiveCNN("M", seed)
            masked = sv.NoSVM("M", seed)
            self.assertEqual(rf.old.state_digest(original), rf.old.state_digest(masked))
            self.assertEqual(original.field, masked.field)
            self.assertEqual(masked.field, 1601)

    def test_scores_and_gradients(self):
        model = sv.NoSVM("M", 0)
        generator = torch.Generator().manual_seed(913)
        x = torch.randn(2, 20, 200, generator=generator)
        x[:, 18] = 1
        x.requires_grad_()
        initial = x.detach().clone()
        od = torch.tensor([-1.0, 1.0])
        counts = torch.ones(2, 100)
        lengths = torch.tensor([200, 200])
        scores = model(x, od, counts, lengths)
        scores.sum().backward()
        self.assertTrue(torch.equal(initial, x))
        self.assertEqual(x.grad[:, 17:19].abs().max().item(), 0)
        grad = model.local.conv1.weight.grad
        self.assertEqual(grad[:, 12:14].abs().max().item(), 0)
        self.assertGreater(grad[:, :12].abs().max().item(), 0)
        self.assertGreater(grad[:, 14].abs().max().item(), 0)
        with torch.no_grad():
            reference = rf.ReceptiveCNN("M", 0)
            initial[:, 17:19] = 0
            expected = reference(initial, od, counts, lengths)
            self.assertTrue(torch.equal(scores, expected))
            initial[:, 17:19] = float("nan")
            check = model.eval()(initial, od, counts, lengths)
            self.assertTrue(torch.equal(expected, check))

    def test_joint_requires_no_sv_warm(self):
        base = rf.OUTPUT
        original = rf.ReceptiveCNN
        cfg = {"seed": 0, "init_sha256": rf.old.state_digest(original("M", 0).local)}
        stub = (None, None, None, None, None, cfg)
        with patch.object(rf, "prepare", return_value=stub):
            ctx = sv.prepare(0, torch.device("cpu"))
        self.assertNotIn("ablation", cfg)
        self.assertEqual(ctx[-1]["ablation"], "M_no_sv")
        self.assertEqual(ctx[-1]["ablation_sha256"], rf.train.digest(sv.__file__))
        with TemporaryDirectory() as tmp, patch.object(sv, "OUTPUT", Path(tmp)):
            with sv.experiment():
                warm, params = rf.initialize(ctx, "M", "warm")
                self.assertIsInstance(warm, sv.NoSVM)
                source = Path(tmp) / "0" / "M" / "warm"
                source.mkdir(parents=True)
                rf.train.dump(source / "result.json", cfg)
                with self.assertRaisesRegex(ValueError, "Unmatched run"):
                    rf.initialize(ctx, "M", "joint")
                row = dict(checkpoint_sha256="warm_check", probes=[dict(loss=0.5)])
                with patch.object(
                    rf, "load_checkpoint", return_value=(warm.state_dict(), row)
                ) as load:
                    model, joint = rf.initialize(ctx, "M", "joint")
                    load.assert_called_once_with(source, params)
                self.assertIsInstance(model, sv.NoSVM)
                self.assertEqual(joint["warm_sha256"], "warm_check")
                self.assertEqual(joint["steps"], rf.data.SCHEDULES[0][1][0])
                self.assertEqual(joint["budget"], 300000)
        self.assertIs(rf.ReceptiveCNN, original)
        self.assertEqual(rf.OUTPUT, base)


if __name__ == "__main__":
    unittest.main()
