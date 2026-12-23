"""Fold isolation, exact coverage and analytic checks for P0."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from dcr.cnn_history_eval import EvalSet
from scripts import cnn_sv35_calibration as cal
from scripts.master_table_fixed180 import fit_beta


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        # A synthetic, fully observed validation cohort with duplicate accounts
        # and multiple charts within each family.
        rng = np.random.default_rng(4)
        n = 30
        raw = rng.normal(size=n)
        rows = pd.DataFrame(
            dict(
                split="val",
                player_id=np.repeat(np.arange(12), n),
                player_id_base=np.repeat(np.arange(6), 2 * n),
                beatmap_id=np.tile(np.arange(n), 12),
                loss=rng.normal(size=12 * n) + np.tile(raw, 12),
            )
        )
        cv = cal.CalibrationCV.__new__(cal.CalibrationCV)
        cv.val = EvalSet(rows, "val")
        cv.family = np.repeat(np.arange(5), 6)
        cv.frames = np.tile([8000, 20000, 30000], 10)
        cv.masks = cal.study.duration_masks(cv.val, cv.frames)
        cv.folds = {k: list(cal.make_folds(cv.val, cv.family, k)) for k in cal.METHODS}
        self.cv, self.ds, self.raw = cv, cv.val, raw

    def test_families_and_accounts_are_disjoint(self):
        ds = self.ds
        self.assertEqual(len(self.cv.folds["family"]), 15)
        self.assertEqual(len(self.cv.folds["account"]), 5)
        for by, schedule in self.cv.folds.items():
            all_eval = []
            for _, train, ev in schedule:
                self.assertFalse(np.intersect1d(train, ev).size)
                if by == "family":
                    a, b = self.cv.family[ds.ia], self.cv.family[ds.ib]
                    self.assertFalse(
                        set(np.r_[a[train], b[train]]) & set(np.r_[a[ev], b[ev]])
                    )
                else:
                    self.assertFalse(set(ds.account[train]) & set(ds.account[ev]))
                all_eval.extend(ev)
            np.testing.assert_array_equal(np.sort(all_eval), np.arange(len(ds.y)))

    def test_fitted_slopes_exclude_both_held_folds(self):
        ds, cv, raw = self.ds, self.cv, self.raw
        prior = cv.crossfit(raw)
        _, fit, ev = cv.folds["family"][2]
        held = set(cv.family[np.r_[ds.ia[ev], ds.ib[ev]]])
        outside = np.isin(cv.family, list(held))
        changed = outside[ds.ia] | outside[ds.ib]
        ds.y[changed] = 1 - ds.y[changed]
        after = cv.crossfit(raw)
        for k in ("global_beta", "length_beta"):
            np.testing.assert_array_equal(prior[k][ev], after[k][ev])
        expected = fit_beta(raw, ds.ia[fit], ds.ib[fit], ds.y[fit], ds.weight[fit])
        np.testing.assert_allclose(prior["global_beta"][ev], expected, atol=2e-6)
        self.assertTrue(np.isfinite(after["length_loss"]).all())

    def test_slope_bounds_and_closed_form(self):
        dz = np.ones(2)
        w = np.array([3.0, 1.0])
        self.assertAlmostEqual(cal.fit_slope(dz, np.array([1.0, 0.0]), w), np.log(3))
        self.assertEqual(cal.fit_slope(dz, np.zeros(2), w), 1e-6)
        self.assertEqual(cal.fit_slope(dz, np.ones(2), w), 1e3)
        self.assertEqual(cal.fit_slope(np.zeros(2), np.ones(2), w), 1.0)

    def test_scale_change_matches_frozen_and_refitted_apis(self):
        cv, raw = self.cv, self.raw
        first = cv.crossfit(raw, by="account")
        second = cv.crossfit(2 * raw, by="account", include_length=False)
        self.assertNotIn("length_beta", second)
        np.testing.assert_allclose(
            first["global_loss"], second["global_loss"], atol=1e-10
        )
        np.testing.assert_allclose(
            cv.losses(raw, first["global_beta"]), first["global_loss"]
        )
        self.assertFalse(
            np.allclose(cv.losses(2 * raw, first["global_beta"]), first["global_loss"])
        )
        np.testing.assert_array_equal(first["correct"], second["correct"])

    def test_validation_file_guard(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scores.csv"
            table = pd.DataFrame(
                dict(beatmap_id=self.ds.ids, score=self.raw, n_frames=self.cv.frames)
            )
            table.iloc[::-1].to_csv(path, index=False)
            np.testing.assert_array_equal(self.cv.read_scores(path), self.raw)
            table.assign(split="other").to_csv(path, index=False)
            with self.assertRaises(ValueError):
                self.cv.read_scores(path)
            table.iloc[1:].to_csv(path, index=False)
            with self.assertRaises(ValueError):
                self.cv.read_scores(path)
        self.ds.split = "other"
        with self.assertRaises(ValueError):
            list(cal.make_folds(self.ds, self.cv.family, "account"))


if __name__ == "__main__":
    unittest.main()
