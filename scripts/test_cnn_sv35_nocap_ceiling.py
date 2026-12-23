"""Synthetic checks for post-hoc no-ceiling pair attribution."""
import unittest

import numpy as np
import pandas as pd

from dcr.cnn_history_eval import EvalSet
from scripts import cnn_sv35_nocap_ceiling as report


def population():
    # First two records are perfect with different chart sizes. The third has
    # two lost 50-point units but beats record 0 under smoothed ACC.
    notes = pd.Series([100, 400, 400, 250, 100], index=[11, 12, 13, 14, 15])
    lost = np.array([0, 0, 2, 50, 9])
    values = np.log((lost+1)/(6*(1+notes.to_numpy()))).astype(np.float32)
    rows = pd.DataFrame(dict(player_id=[1]*5, player_id_base=[1]*5,
                             beatmap_id=notes.index, split="test", loss=values))
    return EvalSet(rows, "test"), notes


class CeilingTests(unittest.TestCase):
    def test_disjoint_groups_and_smoothing(self):
        ds, notes = population()
        groups, flags = report.partition(ds, notes)
        count = report.record_stats(ds.rows, notes)
        self.assertEqual(count["high"], 3)
        self.assertEqual(count["perfect"], 2)
        self.assertEqual(count["incompatible"], 0)
        for key, n in (("old", 1), ("one_high", 6), ("two_high", 3), ("both_perfect", 1)):
            self.assertEqual(groups[key].sum(), n)
            self.assertAlmostEqual(count["groups"][key]["share"], n/10)
        self.assertTrue(flags["tie_without_smoothing"][groups["both_perfect"]].all())
        self.assertTrue(flags["flipped_without_smoothing"][(ds.ia == 0) & (ds.ib == 2)].all())
        self.assertTrue(np.all(sum(groups[key].astype(int) for key in report.BINS) == 1))

    def test_short_perfect_can_remain_below_ceiling(self):
        notes = pd.Series([20, 50, 50], index=[100, 101, 102])
        rows = pd.DataFrame(dict(beatmap_id=notes.index, loss=np.log(np.array([1., 1., 1.2]) /
                                                                  (6*(notes.to_numpy()+1)))))
        a = report.infer(rows, notes)
        np.testing.assert_array_equal(a["plausible"], [True, True, False])
        np.testing.assert_array_equal(a["perfect"], [True, True, False])
        np.testing.assert_array_equal(a["high"], [False, True, True])

    def test_contributions_and_fixed_reference(self):
        ds, notes = population()
        d = np.arange(5, dtype=float) * 3
        scores = {k: {"ensemble": np.stack([x, np.zeros_like(x)])} for k, x in (("O", d), ("A", -d))}
        fit = dict(beta=.75, sat=dict(a=1.3, c=.1), sat0=dict(a=1.5, c=0.), noise=dict(k=1., epsilon=.02))
        params = {k: {"ensemble": fit} for k in scores}
        groups = report.breakdown(ds, scores, params, notes, draws=100)
        for link in ("bt", "sat"):
            key = "A."+link+"-O."+link
            actual = sum(groups[k]["contrasts"][key]["contribution"] for k in report.BINS)
            diff = d[ds.ib]-d[ds.ia]
            z = report.ev.predict(diff, fit)[link]
            expected = np.average((2*ds.y-1)*z, weights=ds.weight)
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(groups["both_perfect"]["metrics"]["O.acc"], 0.)
        self.assertEqual(groups["both_perfect"]["metrics"]["A.acc"], 1.)
        self.assertEqual(groups["both_perfect"]["labels"]["tie_without_smoothing"]["share"], 1.)
        self.assertEqual(groups["ge6"]["pairs"], 6)
        self.assertEqual(groups["ge6_changed"]["pairs"] + groups["ge6_unchanged"]["pairs"], 6)
        self.assertEqual(groups["changed"]["pairs"] + groups["unchanged"]["pairs"], len(ds.y))
        ref = groups["all"]["metrics"].copy()
        ref["O.bt"] += .01
        with self.assertRaises(AssertionError):
            report.breakdown(ds, scores, params, notes, expected=ref)


if __name__ == "__main__":
    unittest.main()
