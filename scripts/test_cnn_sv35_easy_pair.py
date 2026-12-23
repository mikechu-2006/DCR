"""Synthetic checks for the no-ceiling difficulty-margin diagnostic."""
from itertools import combinations
import unittest

import numpy as np
import pandas as pd

from scripts import cnn_sv35_easy_pair as ep


class EasyPairTest(unittest.TestCase):
    def labels(self, passed, max_pairs):
        segment = np.array([2, 1, 1, 2, 1, 1, 1, 1, 3])
        d = np.array([6., 9., 7., 1., 6., 3., 2., 5., 8.])
        records = pd.DataFrame(dict(player_id=segment, player_id_base=(segment < 3).astype(int),
                                    loss=np.log1p(-np.where(passed, .965, .94))))
        labels = {}
        for block in ep.chunks(records, d, np.arange(len(d)), np.full(len(d), 10), max_pairs=max_pairs):
            for i, key in enumerate(block["char_key"]):
                b, a = divmod(int(key), 65536)
                other = segment == segment[a]
                self.assertEqual(segment[a], segment[b])
                self.assertAlmostEqual(block["w"][i], 2/(other.sum()-1))
                all_passes = d[other & passed]
                other[[a, b]] = False
                scores = sorted(d[other & passed], reverse=True)
                for k in (1, 3):
                    np.testing.assert_allclose(block["skill"][k][i],
                                               scores[k-1] if len(scores) >= k else np.nan)
                s = block["skill"][3][i]
                label = ep.assign(s-max(d[a], d[b]), s-min(d[a], d[b]), 3)
                # Check the equivalent training shortcut for "both easy" only.
                self.assertEqual(label == 3, np.count_nonzero(all_passes >= max(d[a], d[b])+3) >= 3)
                labels[(a, b)] = int(label)
        self.assertEqual(set(labels), {(a, b) for a, b in combinations(range(len(d)), 2)
                                       if segment[a] == segment[b]})
        return labels

    def test_leave_two_out_and_segment_isolation(self):
        passed = np.array([True, True, True, True, True, False, False, False, True])
        a = self.labels(passed, 1)
        self.assertEqual(a, self.labels(passed, 999))
        self.assertEqual(a[(5, 6)], 3)
        self.assertEqual(a[(1, 5)], 0)
        self.assertEqual(a[(0, 3)], 0)
        passed[[5, 6]] = True
        self.assertEqual(a[(5, 6)], self.labels(passed, 2)[(5, 6)])

    def test_threshold_and_sparse(self):
        np.testing.assert_array_equal(ep.assign(np.array([np.nan, -1, 1, 3]),
                                                np.array([np.nan, 2, 3, 4]), 3), [0, 1, 2, 3])

    def test_match_identical_pairs_and_exclude_unshared(self):
        data = dict(char_key=np.array([1, 1, 2, 2, 3]), group=np.array([3, 2, 3, 2, 3]),
                    slot=np.array([8, 8, 8, 8, 24]), account=np.arange(5),
                    rev=np.array([1., 0., 0., 1., 1.]), strong=np.zeros(5, bool),
                    perfect=np.zeros(5, bool), w=np.array([1., 4., 3., 2., 3.]))
        result = ep.matched(data, exact=True)["both_vs_one_only"]
        self.assertEqual(result["strata"], 2)
        self.assertEqual(result["all"]["left"]["weight"], 3)
        self.assertAlmostEqual(result["all"]["left"]["overlap"], 3/7)
        self.assertAlmostEqual(result["all"]["delta"], -1/3)
        self.assertIsNone(result["all"]["interval"])
        self.assertIsNone(result["tail"]["left"]["reverse_rate"])
        self.assertAlmostEqual(ep.matched(data, exact=False)["both_vs_one_only"]["all"]["delta"], 1/4-2/6)
        self.assertEqual(ep.tail_accounts(data)["both"]["reversing_accounts"], 1)

    def test_account_sampling_is_paired(self):
        side = np.ones((60, 3))
        side[:, 1] = np.arange(60) % 2
        interval = ep.paired_interval(side, side, draws=100)
        self.assertEqual(interval["reverse"], [0., 0.])

    def test_test_split_is_forbidden(self):
        with self.assertRaises(ValueError):
            ep.study("test")


if __name__ == "__main__":
    unittest.main()
