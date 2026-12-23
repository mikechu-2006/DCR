"""Analytic threshold checks and consistency with frozen scoring artifacts."""

import math
import unittest

import numpy as np
import torch

from scripts import cnn_sv35_curve_export as export, cnn_sv35_curve_probe as probe
from dcr.cnn_history import square_threshold


class Curve(unittest.TestCase):
    def test_spike_and_uniform(self):
        # 1% high notes vs uniform notes with an OD shift. Ignore empty cells.
        x = torch.tensor([[0.0, 12.0, 100.0], [8.0, 8.0, 100.0]], dtype=torch.double)
        w = torch.tensor([[99.0, 1.0, 0.0], [99.0, 1.0, 0.0]], dtype=torch.double)
        z = export.curve(x, w, torch.tensor([0.0, 0.5]))
        np.testing.assert_allclose(z[:, 0], [2.0, 0.2])
        np.testing.assert_allclose(z[:, 1], [0.01, 1.0])
        np.testing.assert_allclose(z[0, 2:], 12 - 10 * np.array(export.GRID))
        np.testing.assert_allclose(z[1, 2:], 8.5 - np.array(export.GRID))
        self.assertGreater(
            z[0, 2 + export.GRID.index(0.3)], z[1, 2 + export.GRID.index(0.3)]
        )
        self.assertLess(
            z[0, 2 + export.GRID.index(0.6)], z[1, 2 + export.GRID.index(0.6)]
        )

    def test_log_budget_derivative(self):
        g = torch.Generator().manual_seed(13)
        r = torch.randn((10, 128), generator=g, dtype=torch.double)
        p = torch.randint(0, 5, r.shape, generator=g).double()
        z = export.curve(r, p, torch.arange(10))
        eps = 1e-5

        def root(q):
            return square_threshold(r, p, delta=0.16 * math.exp(-q))[0]

        torch.testing.assert_close(
            z[:, 0], (root(eps) - root(-eps)) / (2 * eps), atol=1e-8, rtol=1e-7
        )
        np.testing.assert_allclose(z[:, 2 + export.ANCHOR], root(0) + torch.arange(10))

    def test_archived_outputs(self):
        directory = probe.OUT
        if not (directory / "arms.json").exists():
            self.skipTest("Requires curve diagnostics")
        e = probe.e
        out = e.read(directory / "arms.json")
        prev = e.read(e.OUT / "heldout.json")
        self.assertEqual(out["fit"], e.sha(directory / "fit.json"))
        self.assertEqual(e.read(directory / "fit.json")["code"], e.sha(probe.__file__))
        for mode in ("full", "dan"):
            metrics = out["scores"][mode]["metrics"]
            ref = prev["modes"][mode]["metrics"]["ensemble"]["all"]["metrics"]
            for arm in ("L", "Ld"):
                self.assertAlmostEqual(metrics[arm], ref[arm + ".sat"], places=11)
                self.assertAlmostEqual(
                    metrics[arm + "_acc"], ref[arm + ".acc"], places=11
                )
            self.assertEqual(metrics["curve_acc"], metrics["curved_acc"])
        z = out["scores"]["dan"]["metrics"]
        r = e.read(directory / "sweep_test.json")["scores"][str(probe.Q0)]["metrics"]
        self.assertAlmostEqual(z["curve"], r["selected"], places=11)
