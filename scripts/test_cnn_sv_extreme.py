"""Small regression tests for the SV exclusion study. No external data."""

import itertools
import unittest

import numpy as np
import pandas as pd
from scripts import cnn_sv_choice as choice
from scripts import cnn_sv_behavior as behavior
from scripts import cnn_sv_extreme as study
from scripts import cnn_sv_reading as reading
from scripts import cnn_sv_matched_limits as limits
from scripts import cnn_sv_extreme_contrast as contrast


class StudyTests(unittest.TestCase):
    def test_conditional_tail(self):
        p = np.array([0.01, 0.15, 0.99, 0.0, 1.0, 0.7])
        for k in range(len(p) + 2):
            expected = sum(
                np.prod(np.where(mask, p, 1 - p))
                for mask in itertools.product((0, 1), repeat=len(p))
                if sum(mask) >= k
            )
            self.assertAlmostEqual(choice.upper(p, k), expected)
        np.testing.assert_allclose(
            choice.holm([0.2, 0.06, 0.001, 0.05]), [0.2, 0.15, 0.004, 0.15]
        )
        self.assertEqual(limits.smallest_all_positive(13106), 18)

    def test_choice_does_not_count_repeated_months(self):
        f = pd.DataFrame(
            dict(
                split=["train"] * 4,
                sv_range=[1, 0, 0, 0],
                pulses=[7, 0, 0, 0],
                big_active_rate=[4, 0, 0, 0],
            ),
            index=[1, 2, 3, 4],
        )
        frame = pd.DataFrame(
            dict(
                user=[0] * 6 + [1] * 3,
                beatmap_id=[1, 2, 3, 1, 2, 3, 1, 2, 3],
                month=[2] * 3 + [1] * 3 + [1] * 3,
                cs=[1, 1, 1, 1, 0, 0, 1, 0, 1],
            ),
            dtype=int,
        )
        frame.cs = frame.cs.astype(bool)
        t = choice.test(frame, f)
        self.assertEqual(t.loc[1, "matched"], 2)
        self.assertAlmostEqual(t.loc[1, "p"], 2 / 9)
        self.assertEqual(t.loc[4, "p"], 1.0)

    def test_reference_uses_other_training_charts_only(self):
        features = pd.DataFrame(
            dict(
                split=["train"] * 5 + ["val"] * 2,
                sv_range=[0] * 6 + [1],
                pulses=[0] * 6 + [80],
            )
        )
        cells = pd.DataFrame(
            dict(
                user=[1] * 7 + [2] * 7,
                beatmap_id=list(range(7)) * 2,
                cs=[False] * 5 + [True, True] + [True] + [False] * 5 + [True],
            )
        )
        t = behavior.usage(cells, features)
        self.assertEqual(t.loc[6, "cs_support"], 1)
        self.assertEqual(t.loc[5, "eligible_users"], 1)
        self.assertEqual(t.loc[1, "eligible_users"], 0)

    def test_physical_motion(self):
        t = np.array([1000.0, 2800.0, 2810.0, 2820.0])
        a = reading.measure(t, np.array([0.0]), np.array([0.25]))
        self.assertEqual(a, (0.0, 0.0, 0.0))
        first = reading.measure(
            t, np.array([0.0, 400.0, 1000.0]), np.array([1.0, 2.0, 1.0])
        )
        np.testing.assert_allclose(first, [0.25, 0.1, 0.25])
        short = reading.measure(
            t, np.array([0.0, 400.0, 401.0]), np.array([1.0, 2.0, 1.0])
        )
        self.assertLess(short[0], 0.01)

    def test_masks_ignore_outcome_columns(self):
        f = pd.DataFrame(
            dict(
                big_active_rate=[3.99, 4.0, 4.0, 4.0, 0.0],
                motion_dense=[0.8, 0.5, 0.1, 0.1, 0.0],
                cs_support=[5, 0, 0, 1, 1],
                sv_rate=[5.0] * 5,
                cs_lift=[0.0] * 5,
                active_block_fraction=[1.0] * 5,
                exposure_4=[0.1] * 5,
                exposure_1s=[0.5] * 5,
                over965=[0] * 5,
                win7=[0] * 5,
            )
        )
        a = study.candidates(f)
        np.testing.assert_array_equal(
            a["hybrid_motion50"], [False, True, False, True, False]
        )
        np.testing.assert_array_equal(
            a["active_motion40"], [False, True, False, False, False]
        )
        b = study.candidates(f.assign(over965=500, win7=500))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    def test_bootstrap_shares_accounts(self):
        codes = np.array([0, 1, 1, 2])
        weights = np.array([[1, 2, 3, 4], [2, 4, 6, 8]])
        d = np.array([0.0, 0.25, 1.0, 2.0])
        bounds = contrast.paired_interval(codes, weights, [d, d + 1], 100)
        np.testing.assert_allclose(bounds, [[0, 0], [1, 1]])


if __name__ == "__main__":
    unittest.main()
