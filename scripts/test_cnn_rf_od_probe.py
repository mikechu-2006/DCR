"""Regression tests for fitting and holding out OD corrections."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_od_probe as probe  # noqa: E402


class TestODProbe(unittest.TestCase):
    def test_recover_and_cancel(self):
        rng = np.random.default_rng(4)
        x, dz = rng.normal(size=(2, 200))
        w = rng.uniform(.1, 1, size=len(x))
        y = expit(1.3*x - .4*dz)
        _, b, g = probe.fit(x, dz, y, w)
        np.testing.assert_allclose([b, g], [1.3, -.4], atol=1e-7)
        b0, b, g = probe.fit(x, dz*0, y, w)
        self.assertEqual((b, g), (b0, 0.))

    def test_block_coverage_and_isolation(self):
        ia, ib = np.triu_indices(20, 1)
        ds = SimpleNamespace(ia=ia, ib=ib, y=np.ones_like(ia), account=np.arange(len(ia)) % 10, split="val")
        families = np.arange(20) % 10
        for mode in ("mapset", "account"):
            seen = np.zeros_like(ia)
            ids = families[np.stack((ia, ib))] if mode == "mapset" else ds.account[None]
            for _, held, train in probe.blocks(ds, families, mode):
                seen[held] += 1
                self.assertFalse(np.intersect1d(ids[:, held], ids[:, train]).size)
            self.assertTrue(np.all(seen == 1))
        ds.split = "test"
        with self.assertRaises(ValueError):
            list(probe.blocks(ds, families, "mapset"))

    def test_crossfit_sign_and_held_labels(self):
        rng = np.random.default_rng(720)
        ia, ib = np.triu_indices(40, 1)
        z = rng.normal(size=40)
        v = rng.normal(size=40)
        y = expit(v[ib] - v[ia] + .8*(z[ib] - z[ia]))
        ds = SimpleNamespace(split="val", ia=ia, ib=ib, y=y, weight=np.ones_like(y))
        scores = np.stack([v]*3)
        families = np.arange(40)
        loss, _, rows = probe.score(ds, families, z, scores, "mapset", [.8]*3)
        self.assertLess(loss["head"].mean(), loss["plain"].mean())
        np.testing.assert_allclose(loss["head"], loss["transfer"], atol=1e-6)
        _, held, _ = next(probe.blocks(ds, families, "mapset"))
        ds.y[held] = 1 - ds.y[held]
        _, _, rerun = probe.score(ds, families, z, scores, "mapset", [.8]*3)
        self.assertEqual(rows[0], rerun[0])


if __name__ == "__main__":
    unittest.main()
