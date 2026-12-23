"""Small, synthetic checks for the duration and SV report. No external labels required."""
import unittest

import numpy as np
import pandas as pd

from dcr.cnn_history_eval import EvalSet
from dcr.cnn_dan_eval import target_set
from scripts import cnn_length_test as study
from scripts.cnn_length_patterns import matched


class TestDuration(unittest.TestCase):
    def setUp(self):
        rows = pd.DataFrame(dict(player_id=[1]*6 + [2]*3, player_id_base=[1]*6+[2]*3,
                                 beatmap_id=list(range(6))+[0, 2, 4], split="val",
                                 loss=np.log([.02,.03,.04,.05,.03,.06,.01,.07,.02])))
        self.ds = EvalSet(rows, "val")
        self.f = pd.DataFrame(dict(seconds=[60,120,120.01,240,240.01,420], nps=15., od=8.,
                                  peak16_to_mean=1.3, peak_to_mean=1.5, ln_fraction=.1, gap_fraction=0.,
                                  family=[2,2,3,4,5,6]))

    def test_dan_uses_existing_comparisons(self):
        check = target_set(self.ds)
        mask = study.target_mask(self.ds)
        np.testing.assert_array_equal(mask, check.mask)
        np.testing.assert_array_equal(self.ds.weight[mask], check.weight)

    def test_cuts_and_unordered_pairs(self):
        masks = study.groups(self.ds, self.f)
        cells = ["SS","SM","SL","MM","ML","LL"]
        np.testing.assert_array_equal(sum(masks[x].astype(int) for x in cells), np.ones(len(self.ds.y)))
        self.assertEqual([masks[x].sum() for x in cells], [1,5,5,1,5,1])
        self.ds.ia, self.ds.ib = self.ds.ib, self.ds.ia
        other = study.groups(self.ds, self.f)
        for key in cells:
            np.testing.assert_array_equal(masks[key], other[key])

    def test_leave_one_family_once_even_for_shared_mapset(self):
        ds = self.ds
        delta = np.arange(len(ds.y), dtype=float)
        mask = np.ones(len(delta), bool)
        result = study.leave_set(ds, mask, self.f, delta)
        family = self.f.family.to_numpy()
        means = []
        for family_id in np.unique(family):
            m = (family[ds.ia] != family_id) & (family[ds.ib] != family_id)
            means.append(np.average(delta[m], weights=ds.weight[m]))
        np.testing.assert_allclose([result["min"], result["max"]], [min(means), max(means)])

    def test_matching_uses_overlapping_bins(self):
        ds = self.ds
        table = self.f.assign(seconds=150.)
        sv = ds.ib == 1
        d = np.where(sv, .2, -.1)
        out = matched(ds, table, sv, d, np.ones(len(d), bool))
        for stats in out.values():
            self.assertAlmostEqual(stats["regular"], -.1)
            self.assertAlmostEqual(stats["frequent"], .2)
            self.assertAlmostEqual(stats["retained"], 1.)


if __name__ == "__main__":
    unittest.main()
