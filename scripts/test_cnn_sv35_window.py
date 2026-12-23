"""Controls for paired window comparisons and the aggregate estimators."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts import cnn_sv35_window as w, cnn_sv35_window_summary as summary


class SweepTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(25)
        self.stats = dict(mean=[0.0] * 20, std=[1.0] * 20)

    def test_mask_only(self):
        model = w.base.NoSV("H60", 0, self.stats)
        initial = w.rf.old.state_digest(model)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 578274)
        for arm, field in zip(
            ("H5", "H16", "H60", "H120"), (521, 1601, 6001, 12001), strict=True
        ):
            w.set_radius(model, arm)
            self.assertEqual(model.field, field)
            self.assertEqual(model.radius, model.attention.radius)
            self.assertEqual(w.rf.old.state_digest(model), initial)
        for arm in ("S", "R60"):
            with self.assertRaises(ValueError):
                w.set_radius(w.base.NoSV(arm, 0, self.stats), "H120")

    @torch.no_grad()
    def test_effective_mask(self):
        model = w.base.NoSV("H60", 1, self.stats).eval()
        # A nonzero output projection makes the attention branch observable.
        model.attention.out.weight.normal_(std=0.05)
        args = (
            torch.randn(1, 20, 800),
            torch.randn(1),
            torch.ones(1, 400),
            torch.tensor([800]),
        )

        def local(arm):
            return w.set_radius(model, arm)(*args, return_details=True)[1]["r"]

        h60 = local("H60")
        torch.testing.assert_close(h60, local("H120"), rtol=0, atol=0)
        self.assertGreater((h60 - local("H16")).abs().max().item(), 1e-5)
        torch.testing.assert_close(h60, local("H60"), rtol=0, atol=0)

    def test_comparable_ensemble(self):
        ds = SimpleNamespace(
            ia=np.array([0, 1]),
            ib=np.array([1, 2]),
            y=np.array([0.0, 1.0]),
            weight=np.array([2.0, 1.0]),
        )
        raw = {
            (a, s): np.array([s, 1.0, -1.0])
            for a in summary.ARMS
            for s in summary.SEEDS
        }
        slopes = {f"{a}_{s}": 1.0 for a, s in raw}
        out = summary.two_member(ds, raw, slopes)
        for a in summary.ARMS:
            self.assertAlmostEqual(out[a]["matched"]["gain"], 0)
            self.assertGreater(out[a]["different"]["gain"], 0)
            self.assertEqual(out[a]["different"], out["H60"]["different"])

    def test_no_test_fit(self):
        with self.assertRaisesRegex(ValueError, "Calibration"):
            summary.score_split(SimpleNamespace(split="test"), None, {}, None)


if __name__ == "__main__":
    unittest.main()
