"""Analytic and numerical checks of the P4 performance evaluation."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from dcr.cnn_performance_eval import Curve, evaluate, other_mean, train_grid  # noqa: E402


def rows(split, players, charts, acc):
    return pd.DataFrame(dict(split=split, player_id=players, player_id_base=players,
                             beatmap_id=charts, loss=np.log1p(-np.asarray(acc))))


class PerformanceEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.train = rows("train", [1, 1, 2, 2, 2, 2, 3], [21, 22, 21, 22, 23, 24, 21],
                          [.91, .91, .98, .98, .98, .98, .99])
        self.val = EvalSet(rows("val", [4, 4, 4, 5, 5, 6], [30, 31, 32, 30, 31, 33],
                                [.96, .95, .99, .96, .97, .94]), "val")
        self.charts = {j: (np.full(3, .01 * (j - 30)), np.array([1., 1., 2.]))
                       for j in self.val.ids}

    def test_curve_matches_excess_and_both_inverses(self):
        rng = np.random.default_rng(18)
        for p in (1, 2):
            for r in [rng.normal(5, 2, 1500), np.array([2., 1., 0., 1., 2.]),
                      np.full(15, .01), np.array([.23]), rng.normal(12, 1e-8, 100)]:
                mass = rng.integers(1, 5, len(r))
                curve = Curve(r, mass, p)
                q = np.r_[rng.uniform(.90, .995, 32), 1., 0., .99999999]
                t = curve.performance(q)
                np.testing.assert_allclose(curve.accuracy(t), q, atol=1e-12)
                np.testing.assert_allclose(
                    np.average(np.maximum(0, r - t[:, None])**p, weights=mass, axis=1),
                    1 - q, atol=1e-12)
                self.assertEqual(curve.accuracy(r.max() + 1.), 1.)
                self.assertEqual(curve.performance(1.), r.max())
                self.assertTrue((np.diff(curve.performance(np.sort(q))) >= 0).all())
        # Exactly on the lower knot, then just past it.
        for p in (1, 2):
            curve = Curve([2., 1.], [1., 1.], p)
            self.assertEqual(curve.performance(.5), 1.)
            self.assertLess(curve.performance(.499999), 1.)

    def test_distribution_ignores_singletons(self):
        record, segment = train_grid(self.train, size=12)
        np.testing.assert_allclose(record, [.91] * 4 + [.98] * 8)
        np.testing.assert_allclose(segment, [.91] * 6 + [.98] * 6)

    def test_excludes_own_performance_even_with_two_references(self):
        segment = np.array([0, 1, 0, 1, 0])
        result = other_mean(np.array([2., 5., 4., 1., 3.]), segment)
        np.testing.assert_allclose(result, [3.5, 1., 2.5, 5., 3.])
        with self.assertRaises(ValueError):
            other_mean(np.array([1., 2.]), np.array([0, 1]))

    def test_common_curve_flat_maps_and_loo(self):
        for power in (1, 2):
            out, frame = evaluate(self.train, self.val, self.charts, power)
            json.dumps(out, allow_nan=False)
            self.assertEqual(out["loo_records"], 5)
            self.assertEqual(out["loo_segments"], 2)
            np.testing.assert_allclose(frame.score, frame.integrated)
            self.assertAlmostEqual(out["loo_mae_pp"], out["common_mae_pp"], places=11)
            self.assertAlmostEqual(out["loo_rmse_pp"], out["common_rmse_pp"], places=11)
            self.assertAlmostEqual(out["median_gain_99_95"], .05**(1/power) - .01**(1/power))
            self.assertAlmostEqual(out["median_active_mass_97"], 1.)
            # Independent record-by-record prediction with explicit held-index removal.
            errors = []
            for _, seg in self.val.rows.groupby("player_id"):
                if len(seg) <= 1:
                    continue
                d = .01 * (seg.beatmap_id.to_numpy() - 30)
                cost = np.exp(seg.loss.to_numpy())
                for i in range(len(seg)):
                    theta = np.delete(d - cost**(1/power), i).mean()
                    predicted = np.clip(1 - max(d[i] - theta, 0)**power, 0, 1)
                    errors.append(100 * (predicted - (1 - cost[i])))
            self.assertAlmostEqual(out["loo_mae_pp"], np.mean(np.abs(errors)))
            self.assertAlmostEqual(out["loo_rmse_pp"], np.sqrt(np.mean(np.square(errors))))

    def test_bt_and_ranking_are_independent_of_val_targets(self):
        self.charts[30] = (np.array([0., .7]), np.array([1., 1.]))
        out, frame = evaluate(self.train, self.val, self.charts, 2, baseline=True)
        changed = self.val.rows.iloc[::-1].copy()
        changed.loc[changed.player_id == 4, "loss"] = np.log(.08)
        other, second = evaluate(self.train, EvalSet(changed, "val"), self.charts, 2, baseline=True)
        pd.testing.assert_frame_equal(frame, second)
        self.assertNotEqual(out["loo_mae_pp"], other["loo_mae_pp"])
        np.testing.assert_allclose(frame.score, frame.bt04)
        self.assertAlmostEqual(frame.score.iloc[0], .7 - .4 * np.sqrt(2))
        self.assertTrue(out["loo_exploratory"])
        self.assertNotAlmostEqual(out["loo_mae_pp"], out["common_mae_pp"])
        self.assertEqual(out["nll"], out["readouts"]["bt04"]["nll"])

    def test_refuse_wrong_data(self):
        with self.assertRaisesRegex(ValueError, "Validation"):
            evaluate(self.train, EvalSet(self.val.rows.assign(split="test"), "test"), self.charts, 2)
        with self.assertRaisesRegex(ValueError, "training records"):
            evaluate(self.train.assign(split="val"), self.val, self.charts, 2)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            evaluate(self.train.assign(player_id_base=5), self.val, self.charts, 1)
        with self.assertRaisesRegex(ValueError, "charts"):
            evaluate(self.train, self.val, {}, 1)
        with self.assertRaisesRegex(ValueError, "positive onset"):
            Curve([1, 2], [1, 0], 2)


if __name__ == "__main__":
    unittest.main()
