"""Synthetic controls for target-ACC validation and player weights."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_dan_eval import target_set  # noqa: E402
from dcr.cnn_history_eval import EvalSet  # noqa: E402


class TargetSetTests(unittest.TestCase):
    def setUp(self):
        cut = np.log1p(-.965)
        above = np.nextafter(cut, np.inf)
        below = np.nextafter(cut, -np.inf)
        # Interleaved segments. Segment 9 has two passes, 7 has two failures,
        # and segments 4 and 1 belong to the same base account.
        self.rows = pd.DataFrame([
            (9, 3, 40, cut), (4, 5, 10, cut), (1, 5, 20, above), (7, 8, 30, above),
            (4, 5, 20, above), (1, 5, 10, below), (9, 3, 10, below), (4, 5, 30, above),
            (7, 8, 50, above), (8, 9, 10, above), (8, 9, 20, cut),
        ], columns=["player_id", "player_id_base", "beatmap_id", "loss"],
            index=np.arange(11) * 3).assign(split="val")
        self.val = EvalSet(self.rows, "val")

    def test_boundary_direction_weights_and_segments(self):
        target = target_set(self.val)
        np.testing.assert_array_equal(target.mask, [False, True, True, False, True, False, True])
        np.testing.assert_array_equal(target.weight, [1., 1., 2., 2.])
        np.testing.assert_array_equal(target.account, [0, 0, 0, 1])
        np.testing.assert_array_equal(target.y, [1., 1., 0., 0.])
        self.assertEqual(target.coverage["accounts"], 2)
        self.assertEqual(target.coverage["comparable_segments"], 3)
        self.assertEqual(target.coverage["pairs"], 4)
        self.assertAlmostEqual(target.coverage["share"], 6/11)
        self.assertEqual(target.ids, self.val.ids)
        self.assertEqual(target.coverage["participating_charts"], 3)
        scores = {10: 0., 20: 1., 30: 1., 40: 0., 50: 0.}
        stats = target.evaluate(scores)
        # Positive signed margin for four units of weight and negative for two.
        self.assertAlmostEqual(stats["beta"], np.log(2))
        self.assertAlmostEqual(stats["acc_record"], 4/6)
        self.assertAlmostEqual(stats["nll"], np.log(3) - 2/3*np.log(2))
        self.assertAlmostEqual(target.evaluate(scores, beta=1.)["nll"], np.log1p(np.e)-2/3)
        self.assertEqual(len(self.val.y), 7)

    def test_ties_and_input_validation(self):
        target = target_set(self.val)
        scores = dict.fromkeys(self.val.ids, 1.)
        stats = target.evaluate(scores)
        self.assertEqual(stats["acc_record"], .5)
        self.assertAlmostEqual(stats["nll"], np.log(2))
        with self.assertRaises(ValueError):
            target.evaluate(scores, beta=-1.)
        scores.pop(50)  # Full validation chart coverage is still mandatory.
        with self.assertRaises(ValueError):
            target.evaluate(scores)
        for q in (.9, .98, 0., 1., np.nan):
            with self.subTest(q=q), self.assertRaises(ValueError):
                target_set(self.val, q)
        with self.assertRaises(ValueError):
            target_set(EvalSet(self.rows.assign(split="test"), "test"))


if __name__ == "__main__":
    unittest.main()
