"""Tests for score interpolation, shared midpoint, rankings and frozen metrics."""

from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from scripts import cnn_sv35_curve_midpoint as mid


class Midpoint(unittest.TestCase):
    def test_pair_symmetry(self):
        # One score curve is five times as sensitive to the threshold.
        v = SimpleNamespace(
            roots=np.column_stack([4.0 - mid.GRID, 6.0 - 5 * mid.GRID]),
            a=np.array([0, 1]),
            b=np.array([1, 0]),
            lo=np.log([0.01, 0.04]),
            hi=np.log([0.04, 0.01]),
        )
        np.testing.assert_allclose(np.exp(mid.mean_log(v)), [0.02, 0.02])
        a = mid.coord(mid.mean_log(v), 0.6, 0.7)
        gap = mid.query(v, a)
        self.assertAlmostEqual(gap[0], -gap[1])
        np.testing.assert_allclose(gap[0], 2 - 4 * a[0])
        np.testing.assert_allclose(
            mid.coord(np.log([0.035, 0.005, 0.1]), 0.6, 1), [0.6, 0.1, 1.0]
        )

    def test_integrated_score(self):
        x = np.stack([mid.GRID, 2 * mid.GRID], axis=1)
        v = SimpleNamespace(roots=x, d=x[0])
        np.testing.assert_allclose(
            mid.pooled(v, np.array([0.3, 0.6]), np.array([1.0 / 3, 2.0 / 3])),
            [0.5, 1.0],
        )
        for j, a in enumerate(mid.GRID):
            np.testing.assert_array_equal(mid.interp(x, np.arange(2), a), x[j])

    def test_cycle(self):
        ds = SimpleNamespace(
            rows=pd.DataFrame(dict(player_id=[1, 2, 2, 3, 3, 3, 4, 4, 4]))
        )
        s = SimpleNamespace(ds=ds)
        # Skip the 2-record period, then compare transitive and cyclic triples.
        result = mid.cycles(s, np.array([1, 1, 1, 1, 1, -1, 1]))
        self.assertEqual(result, dict(n=2, cycles=1, ties=0))

    def test_frozen(self):
        e = mid.e
        if not (mid.OUT / "midpoint.json").exists():
            self.skipTest("Requires frozen midpoint artifacts")
        r = e.read(mid.OUT / "midpoint.json")
        f = mid.OUT / "midpoint_val.json"
        self.assertEqual(r["fit"], e.sha(f))
        self.assertEqual(e.read(f)["source"], e.sha(mid.__file__))
        self.assertEqual(e.read(f)["curve"], e.sha(mid.OUT / "fit.json"))
        self.assertEqual(r["cycles"]["L"]["cycles"], 0)
        for k in ("full", "near", "core", "dan"):
            m = r[k]["metrics"]
            self.assertEqual(m["gm_acc"], m["gm_d_acc"])
            self.assertEqual(m["gm_acc"], m["gm_bin_acc"])
        for ratio in [1.25, 1.5, 2.0, 3.0, 4.0]:
            rows = [r["by_gap"][name + str(ratio)] for name in ["le", "gt"]]
            self.assertEqual(sum(x["pairs"] for x in rows), 788061)
            self.assertAlmostEqual(
                sum(x["share"] * x["metrics"]["gm"] for x in rows),
                r["full"]["metrics"]["gm"],
                places=11,
            )


if __name__ == "__main__":
    unittest.main()
