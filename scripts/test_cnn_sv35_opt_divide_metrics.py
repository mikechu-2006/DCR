"""Fixed-budget K-way validation and variable-budget subset diagnostics."""

from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import cnn_sv35_opt_divide_metrics as metrics


class DivideTests(unittest.TestCase):
    def setUp(self):
        # Unbalanced batches and nondivisible stage lengths expose partition bugs.
        self.plan = []
        for i in range(89):
            n = 1 + i % 5
            self.plan.append(
                (
                    [10, 20, 30],
                    np.zeros(n, dtype=int),
                    np.full(n, 1 + i % 2),
                    np.full(n, i % 2, dtype=float),
                    np.full(n, 1 / n),
                )
            )
        ids = np.array([10, 20, 30])
        self.data = SimpleNamespace(
            chart_ids=ids, full=metrics.pool.objective(self.plan[:10], ids)
        )
        frames = np.repeat([12000, 24000, 24001], 3)
        ia, ib = np.triu_indices(len(frames), 1)
        ds = SimpleNamespace(
            split="val",
            ids=range(len(frames)),
            ia=ia,
            ib=ib,
            weight=1.0 + (ia % 3),
            y=(ib % 2).astype(float),
            account=np.arange(len(ia)) % 6,
        )
        self.cv = SimpleNamespace(
            val=ds,
            family=np.arange(len(frames)),
            masks=metrics.study.duration_masks(ds, frames),
            crossfit=self.fit,
        )
        manifest = dict(
            coverage=dict(
                train=dict(pairs=len(self.data.full.y), comparable_charts=len(ids)),
                val=dict(pairs=len(ds.y), charts=len(ds.ids)),
            ),
            plans={
                "0": dict(sha256=metrics.pool.plan_digest(self.plan), warm=[31, 91])
            },
        )
        self.enterContext(
            patch.object(metrics.study.p4, "manifest", return_value=manifest)
        )
        self.enterContext(patch.object(metrics.study, "DRAWS", 80))
        self.dest = Path(self.enterContext(TemporaryDirectory())) / "divide"
        rng = np.random.default_rng(517)
        self.train = {k: rng.normal(size=(k, len(ids))) for k in (1, 3, 9, 27)}
        self.val = {k: rng.normal(size=(k, len(ds.ids))) for k in self.train}

    def fit(self, s, *, include_length):
        self.assertFalse(include_length)
        ds = self.cv.val
        beta = 1 + abs(s[0]) * (1 + ds.ia % 2)
        z = beta * (s[ds.ib] - s[ds.ia])
        return dict(global_beta=beta, global_loss=np.logaddexp(0, z) - ds.y * z)

    def analyze(self, ks=(1, 3, 9, 27)):
        return metrics.analyze(
            self.cv,
            self.data,
            self.plan,
            {k: self.train[k] for k in ks},
            {k: self.val[k] for k in ks},
            self.dest,
        )

    def test_primary_matches_original_three_and_plan(self):
        tables = self.analyze((1, 3, 9))
        result = tables["summary"].set_index("k")
        self.assertAlmostEqual(result.loc[1, "oof_gain"], 0)
        expected, _ = metrics.opt.budget.val_row(self.cv, self.val[3])
        for key in (
            "oof",
            "oof_mean",
            "raw",
            "raw_mean",
            "score_avg_refit",
            "oof_gain",
            "disagree",
        ):
            expected_score = np.average(expected[key], weights=self.cv.val.weight)
            self.assertAlmostEqual(result.loc[3, key], expected_score)
        self.assertNotAlmostEqual(
            result.loc[3, "oof_mean"], result.loc[3, "score_avg_refit"]
        )
        full = metrics.pool.objective(self.plan, self.data.chart_ids)
        for k in (1, 3, 9):
            row = result.loc[k]
            self.assertAlmostEqual(
                row.plan, full.loss_gradient(self.train[k].mean(0))[0]
            )
            members = tables["members"].query("k==@k")
            self.assertEqual(members.steps.sum(), len(self.plan))
            self.assertEqual(members.pairs.sum(), len(full.y))
            own = metrics.pool.objective(
                self.plan[:31:k] + self.plan[31::k], self.data.chart_ids
            )
            self.assertAlmostEqual(
                members.iloc[0].own, own.loss_gradient(self.train[k][0])[0]
            )
            self.assertAlmostEqual(members.plan.mean(), row.plan_single)
            self.assertAlmostEqual(members.train.mean(), row.train_single)
            self.assertAlmostEqual(members.oof.mean(), row.oof)

    def test_all_contrasts_and_lengths(self):
        tables = self.analyze()
        effects = tables["contrasts"].query("metric=='oof_mean'")
        self.assertEqual(
            set(zip(effects.k, effects.reference)),
            {(3, 1), (9, 3), (9, 1), (27, 9), (27, 1)},
        )
        groups = tables["length_contrasts"]
        for row in effects.itertuples():
            block = groups[(groups.k == row.k) & (groups.reference == row.reference)]
            self.assertEqual(set(block.group), set(metrics.study.CELLS))
            self.assertAlmostEqual(block.contribution.sum(), row.delta)
            self.assertAlmostEqual(row.delta, row.oof_delta - row.oof_gain_delta)
            self.assertAlmostEqual(row.delta, row.value - row.control)
            self.assertLessEqual(row.account_lo, row.account_hi)
            self.assertLessEqual(row.min, row.max)
        for name, table in tables.items():
            pd.testing.assert_frame_equal(
                pd.read_csv(self.dest / (name + ".csv")), table, check_dtype=False
            )

    def test_nested_triplets(self):
        report = self.analyze()
        rows = report["nested"]
        self.assertEqual(len(rows), 13)
        self.assertAlmostEqual(
            rows.iloc[0].pooled, report["summary"].set_index("k").loc[3, "oof_mean"]
        )
        nine = rows.query("parent_k == 9")
        self.assertEqual(nine.iloc[2].children, "2,11,20")
        self.assertEqual(nine.steps.sum(), len(self.plan))
        self.assertEqual(nine.pairs.sum(), sum(len(b[1]) for b in self.plan))
        self.assertTrue((rows.gain >= -1e-12).all())
        np.testing.assert_allclose(rows.delta, rows.child_avg - rows.single - rows.gain)

    def test_uniform_subsets_and_full_budget_endpoint(self):
        self.assertEqual(metrics.subsets(9, 3), list(combinations(range(9), 3)))
        for size in (3, 9):
            selected = metrics.subsets(27, size)
            self.assertEqual(len(set(selected)), 100)
            self.assertTrue(all(len(set(m)) == size for m in selected))
            self.assertEqual(selected, metrics.subsets(27, size))
        tables = self.analyze()
        groups = tables["subsets"]
        self.assertEqual(groups.query("k==9 and size==3").iloc[0].draws, 84)
        self.assertEqual(groups.query("k==27 and size==9").iloc[0].draws, 100)
        for row in tables["summary"].itertuples():
            block = groups[groups.k == row.k].set_index("size")
            self.assertAlmostEqual(block.loc[1, "oof_mean"], row.oof)
            self.assertAlmostEqual(block.loc[row.k, "oof_mean"], row.oof_mean)
            self.assertAlmostEqual(block.loc[row.k, "budget_fraction"], 1)
            self.assertEqual(
                block.loc[row.k, "mean_pairs"], sum(len(p[1]) for p in self.plan)
            )
        # Ensure the subset baseline only uses members of that actual subset.
        trial = tables["subset_draws"].query("k==27 and size==3").iloc[0]
        idx = list(map(int, trial.members.split(",")))
        expected, _ = metrics.opt.budget.val_row(self.cv, self.val[27][idx])
        for key in ("oof", "oof_mean", "oof_gain"):
            self.assertAlmostEqual(
                trial[key], np.average(expected[key], weights=self.cv.val.weight)
            )

    def test_reject_wrong_plan_and_incomplete_ensembles(self):
        with self.assertRaises(ValueError):
            self.analyze((3, 9))
        with patch.object(self.cv.val, "split", "other"), self.assertRaises(ValueError):
            self.analyze()
        self.plan.reverse()
        with self.assertRaises(ValueError):
            self.analyze()
        self.plan.reverse()
        self.val[3] = self.val[3][:2]
        with self.assertRaises(ValueError):
            self.analyze((1, 3))
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
