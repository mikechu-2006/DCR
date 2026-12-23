"""Synthetic three-plan validation checks. No experiment files required."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import cnn_sv35_opt_nine_metrics as m


class NineTests(unittest.TestCase):
    def setUp(self):
        frames = np.repeat([12000, 24000, 24001], 3)
        ia, ib = np.triu_indices(len(frames), 1)
        ds = SimpleNamespace(
            split="val",
            ids=np.arange(len(frames)),
            ia=ia,
            ib=ib,
            weight=1.0 + ia % 3,
            y=(ib % 2).astype(float),
            account=np.arange(len(ia)) % 6,
        )
        self.cv = SimpleNamespace(
            val=ds,
            family=ds.ids,
            crossfit=self.fit,
            masks=m.study.duration_masks(ds, frames),
        )
        self.plans = [
            [
                (
                    [10, 20, 30],
                    np.array([0]),
                    np.array([1 + i % 2]),
                    np.array([i % 2], float),
                    np.ones(1),
                )
                for i in range(12 + p)
            ]
            for p in m.PARENTS
        ]
        ids = np.array([10, 20, 30])
        self.data = SimpleNamespace(
            chart_ids=ids, full=m.pool.objective(self.plans[0], ids)
        )
        manifest = dict(
            coverage=dict(
                train=dict(comparable_charts=3, pairs=12),
                val=dict(charts=len(frames), pairs=len(ia)),
            ),
            plans={
                str(p): dict(sha256=m.pool.plan_digest(plan), warm=[5 + p, 5 + p])
                for p, plan in enumerate(self.plans)
            },
        )
        self.enterContext(patch.object(m.study.p4, "manifest", return_value=manifest))
        self.enterContext(patch.object(m.study, "DRAWS", 60))
        self.dest = Path(self.enterContext(TemporaryDirectory())) / "nine"
        rng = np.random.default_rng(911)
        self.train = {
            a: rng.normal(size=(n * 3, len(ids))) for a, n in m.PER_PARENT.items()
        }
        self.val = {
            a: rng.normal(size=(n * 3, len(frames))) for a, n in m.PER_PARENT.items()
        }

    def fit(self, s, *, include_length):
        self.assertFalse(include_length)
        ds = self.cv.val
        beta = 1.0 + abs(s[0]) * (1 + ds.ia % 2)
        z = beta * (s[ds.ib] - s[ds.ia])
        return dict(global_beta=beta, global_loss=np.logaddexp(0, z) - ds.y * z)

    def analyze(self):
        return m.analyze(
            self.cv, self.data, self.plans, self.train, self.val, self.dest
        )

    def test_three_and_nine_calibration_and_training(self):
        t = self.analyze()
        rows = t["summary"].set_index("model")
        common = m.pool.objective(sum(self.plans, []), self.data.chart_ids)
        for a, r in rows.iterrows():
            values, _, _, _ = m.split._validation(self.cv, self.val[a])
            for name in m.MAIN:
                self.assertAlmostEqual(r[name], m.avg(values[name], self.cv.val.weight))
            self.assertAlmostEqual(r.within_gain + r.between_gain, r.oof_gain)
            self.assertAlmostEqual(
                r.plan, common.loss_gradient(self.train[a].mean(0))[0]
            )
            self.assertAlmostEqual(
                r.train, self.data.full.loss_gradient(self.train[a].mean(0))[0]
            )
            members = t["members"].query("model==@a")
            self.assertEqual(members.steps.sum(), 39)
            self.assertAlmostEqual(members.oof.mean(), r.oof)
            self.assertLessEqual(r.parent_logit_var, r.logit_var + 1e-12)
            if a != "long":
                triples = t["triples"].query("model==@a")
                self.assertEqual(len(triples), 84)
                self.assertEqual(triples.same_plan.sum(), 3)
                self.assertAlmostEqual(
                    triples[triples.same_plan].oof_mean.mean(), r.parent_mean
                )
                self.assertGreaterEqual(triples.oof_mean.mean(), r.oof_mean - 1e-12)
        self.assertAlmostEqual(rows.loc["long", "within_gain"], 0.0)
        self.assertAlmostEqual(
            rows.loc["long", "between_gain"], rows.loc["long", "oof_gain"]
        )
        self.assertNotAlmostEqual(
            rows.loc["fixed", "score_avg_refit"], rows.loc["fixed", "oof_mean"]
        )
        for name, table in t.items():
            pd.testing.assert_frame_equal(
                pd.read_csv(self.dest / (name + ".csv")), table, check_dtype=False
            )

    def test_paired_parent_subsets_and_length_contributions(self):
        t = self.analyze()
        parents = t["parents"]
        self.assertEqual(len(parents), 18)
        for row in parents.itertuples():
            ids = [int(p[1:]) for p in row.parents.split("+")]
            n = m.PER_PARENT[row.model]
            indices = [n * p + i for p in ids for i in range(n)]
            expected = m.split._validation(self.cv, self.val[row.model][indices])[0]
            self.assertAlmostEqual(
                row.oof_mean, m.avg(expected["oof_mean"], self.cv.val.weight)
            )
            self.assertEqual(row.k, len(indices))
            self.assertEqual(row.pairs, sum(len(self.plans[i]) for i in ids))
        effects = t["contrasts"].query("metric=='oof_mean'")
        self.assertEqual(set(zip(effects.model, effects.reference)), set(m.PAIRS))
        for r in effects.itertuples():
            self.assertAlmostEqual(
                r.delta, r.oof_delta - r.within_gain_delta - r.between_gain_delta
            )
            self.assertLessEqual(r.account_lo, r.account_hi)
            self.assertLessEqual(r.min, r.max)
            cells = t["length_contrasts"]
            cells = cells[(cells.model == r.model) & (cells.reference == r.reference)]
            self.assertAlmostEqual(cells.contribution.sum(), r.delta)
            groups = t["parent_contrasts"]
            one = groups[
                (groups.model == r.model)
                & (groups.reference == r.reference)
                & (groups.metric == "oof_mean")
                & (groups.n_parents == 1)
            ]
            self.assertAlmostEqual(one.delta.mean(), r.delta + r.between_gain_delta)
            pooled = t["contrasts"].query("metric=='parent_mean'")
            match = pooled[
                (pooled.model == r.model) & (pooled.reference == r.reference)
            ].iloc[0]
            self.assertAlmostEqual(match.delta, one.delta.mean())

    def test_order_counts_and_split_checks(self):
        self.plans.reverse()
        with self.assertRaises(ValueError):
            self.analyze()
        self.plans.reverse()
        with patch.object(self.cv.val, "split", "other"), self.assertRaises(ValueError):
            self.analyze()
        self.val["long"] = self.val["long"][:2]
        with self.assertRaises(ValueError):
            self.analyze()
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
