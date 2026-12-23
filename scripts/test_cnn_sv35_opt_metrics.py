"""Small labeled fixtures exercise train, family calibration and paired contrasts."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import cnn_sv35_opt_metrics as opt
from scripts.cnn_sv35_seed_coverage import Comparisons


class OptMetricTests(unittest.TestCase):
    def setUp(self):
        # Three charts per duration, including both boundary frame counts.
        frames = np.repeat([12000, 24000, 24001], 3)
        ia, ib = np.triu_indices(len(frames), 1)
        self.ds = ds = SimpleNamespace(
            split="val",
            ids=range(len(frames)),
            ia=ia,
            ib=ib,
            y=(ia % 3 == 1).astype(float),
            weight=1.0 + (ib % 4),
            account=np.arange(len(ia)) % 5,
        )
        self.cv = SimpleNamespace(
            val=ds,
            family=np.arange(len(frames)),
            masks=opt.study.duration_masks(ds, frames),
            crossfit=self.crossfit,
        )
        self.data = SimpleNamespace(
            chart_ids=np.arange(4),
            full=Comparisons(
                np.array([0, 0, 1]),
                np.array([1, 2, 3]),
                np.array([1.0, 0.5, 0.0]),
                np.array([4.0, 1.0, 3.0]),
            ),
        )
        coverage = dict(
            train=dict(pairs=3, comparable_charts=4),
            val=dict(pairs=len(ia), charts=len(frames)),
        )
        self.enterContext(
            patch.object(opt.study.p4, "manifest", return_value=dict(coverage=coverage))
        )
        self.enterContext(patch.object(opt.study, "DRAWS", 80))
        self.dest = Path(self.enterContext(TemporaryDirectory())) / "new"
        rng = np.random.default_rng(21)
        self.train = {name: rng.normal(size=(3, 4)) for name in ("a", "b")}
        self.val = {name: rng.normal(size=(3, 9)) for name in ("a", "b")}
        self.members = rng.normal(size=(3, 9))
        self.calls = 0

    @staticmethod
    def loss(z, y):
        return np.logaddexp(0, z) - y * z

    def logits(self, s):
        ds = self.ds
        beta = 1 + np.abs(s[..., 0, None]) * (1 + ds.ia % 2)
        return beta, beta * (s[..., ds.ib] - s[..., ds.ia])

    def crossfit(self, s, include_length):
        self.calls += 1
        self.assertFalse(include_length)
        beta, z = self.logits(s)
        return dict(global_beta=beta, global_loss=self.loss(z, self.ds.y))

    def analyze(self, split=None):
        return opt.analyze(
            self.cv,
            self.data,
            self.train,
            self.val,
            self.dest,
            [("a", "b"), ("b", "a")],
            split_val=split,
        )

    def test_objectives_and_order_of_averaging(self):
        tables = self.analyze()
        self.assertEqual(self.calls, 8)
        self.assertTrue(tables["split"].empty)
        row = tables["summary"].set_index("model").loc["a"]
        ds = self.ds
        z = self.logits(self.val["a"])[1]
        singles = np.average(self.loss(z, ds.y), axis=1, weights=ds.weight)
        np.testing.assert_allclose(singles, [row[f"oof_{i}"] for i in opt.SEEDS])
        self.assertAlmostEqual(row.oof, singles.mean())
        self.assertAlmostEqual(row.single_sd, singles.std(ddof=1))
        self.assertAlmostEqual(
            row.oof_mean, np.average(self.loss(z.mean(0), ds.y), weights=ds.weight)
        )
        self.assertNotAlmostEqual(row.oof_mean, row.score_avg_refit)
        t = self.data.full
        x = self.train["a"]
        raw = x[:, t.b] - x[:, t.a]
        losses = np.average(self.loss(raw, t.y), axis=1, weights=t.weight)
        self.assertAlmostEqual(row.train, losses.mean())
        self.assertAlmostEqual(row.train_sd, losses.std(ddof=1))
        self.assertAlmostEqual(
            row.train_mean, np.average(self.loss(raw.mean(0), t.y), weights=t.weight)
        )
        for name, table in tables.items():
            restored = pd.read_csv(self.dest / f"{name}.csv")
            pd.testing.assert_frame_equal(restored, table, check_dtype=False)

    def test_pairs_share_accounts_and_keep_calibration_for_all_groups(self):
        tables = self.analyze()
        left, right = tables["contrasts"].iloc[0], tables["contrasts"].iloc[1]
        self.assertAlmostEqual(left.delta, -right.delta)
        self.assertAlmostEqual(left.account_lo, -right.account_hi)
        self.assertAlmostEqual(left.account_hi, -right.account_lo)
        self.assertAlmostEqual(left["max"], -right["min"])
        self.assertEqual(left.max_without, right.min_without)
        summary = tables["summary"].set_index("model")
        for metric in ("train", "oof"):
            for seed in opt.SEEDS:
                key = f"{metric}_{seed}"
                self.assertAlmostEqual(
                    left[f"{metric}_delta_{seed}"],
                    summary.loc["a", key] - summary.loc["b", key],
                )
        cells = tables["length_contrasts"].query("model=='a'")
        self.assertEqual(set(cells.group), set(opt.study.CELLS))
        self.assertEqual(cells.pairs.sum(), len(self.ds.y))
        self.assertAlmostEqual(cells.share.sum(), 1.0)
        self.assertAlmostEqual(cells.contribution.sum(), left.delta)
        self.assertEqual(self.calls, 8)

    def test_short_ensemble_on_left_and_seed_zero(self):
        tables = self.analyze(self.members)
        self.assertEqual(self.calls, 12)
        split = (
            tables["split"]
            .query("method=='oof_mean' and reference=='a'")
            .set_index("scope")
        )
        z = self.logits(self.members)[1].mean(0)
        expected = np.average(self.loss(z, self.ds.y), weights=self.ds.weight)
        for scope in ("oof", "oof_0"):
            self.assertAlmostEqual(split.loc[scope, "value"], expected)
            self.assertAlmostEqual(
                split.loc[scope, "delta"], expected - tables["summary"].iloc[0][scope]
            )

    def test_reject_bad_input_before_export(self):
        with self.assertRaises(ValueError):
            self.analyze(self.members[:2])
        with patch.object(self.ds, "split", "other"), self.assertRaises(ValueError):
            self.analyze()
        with (
            patch.object(self.data, "chart_ids", np.arange(3)),
            self.assertRaises(ValueError),
        ):
            self.analyze()
        self.val["a"][1, 1] = np.nan
        with self.assertRaises(ValueError):
            self.analyze()
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
