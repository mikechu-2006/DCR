"""Synthetic smoke tests for the local-only replay and time-shift probes."""
import lzma
import unittest

import numpy as np

from scripts.cnn_sv35_replay_probe import pair_keys, presses
from scripts.cnn_sv35_replay_summary import compare
from scripts.cnn_sv35_shift_probe import shifted


class ReplayProbeTest(unittest.TestCase):
    def test_frames(self):
        # Chord, hold, re-press, a negative starting time and an RNG trailer.
        f = b"-100|0|0|0,125|5|0|0,10|5|0|0,10|4|0|0,15|5|0|0,-12345|0|0|123"
        out = presses(lzma.compress(f, format=lzma.FORMAT_ALONE))
        self.assertEqual([a.tolist() for a in out], [[25, 60], [], [25], []])

    def test_one_to_one(self):
        notes = np.array([0, 100, 200, 320, 450], np.int32)
        actual = np.array([-500, 1, 194, 324, 333, 820], np.int64)
        np.testing.assert_allclose(pair_keys(notes, actual, 110), [1, np.nan, -6, 4, np.nan])
        np.testing.assert_allclose(pair_keys(notes, actual, 5), [1, np.nan, np.nan, 4, np.nan])

    def test_replay_intercept(self):
        # Ten full windows of equal density with monotonically growing spread.
        t = np.arange(201) * 200
        bins, lane = t // 4000, np.arange(len(t)) % 4
        ev = np.column_stack((t, lane, -np.ones_like(t)))
        err = (bins + 1.) * np.where((np.arange(len(t)) // 4) % 2, 1, -1)
        models = {"H60_0": bins, "M_0": -bins}
        a = compare(ev, err, models, 4, 110)
        b = compare(ev, err + 67 - 9 * lane, models, 4, 110)
        self.assertEqual(a["pairs"], 45)
        self.assertAlmostEqual(a["equal_nps_H60_0_sd"], 1.)
        self.assertAlmostEqual(a["equal_nps_M_0_sd"], 0.)
        for key in ("H60_0", "H60_0_sd", "gap_ms", "equal_nps_H60_0"):
            self.assertAlmostEqual(a[key], b[key])

    def test_anchoring(self):
        ev = np.array([[6, 0, -1], [6, 1, 158], [427, 0, -1]])
        expected = [[200, 0, -1], [200, 1, 352], [621, 0, -1]]
        for shift in range(20):
            np.testing.assert_array_equal(shifted(ev, shift, True), expected)
            self.assertEqual(shifted(ev, shift, False)[1, 2], 158 + shift)


if __name__ == "__main__":
    unittest.main()
