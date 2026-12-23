"""Tests for H60 batch-size summaries and the optional 2x2 LR interaction."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import cnn_sv35_seed_batch_summary as summary


class BatchSummaryTests(unittest.TestCase):
    def test_auto_double(self):
        with (
            tempfile.TemporaryDirectory() as dest,
            patch.object(
                summary.ctrl, "folder", side_effect=lambda a, s: Path(dest) / str(s) / a
            ),
        ):

            def choose():
                return summary.select(["scaled", "large"])

            self.assertEqual(choose(), (("large", "scaled"), ("baseline",)))
            for s in summary.SEEDS:
                p = Path(dest) / str(s) / "double"
                p.mkdir(parents=True)
                (p / "result.json").write_text("{}")
            self.assertEqual(choose()[1], ("baseline", "double"))
            self.assertEqual(summary.select(["large"])[1], ("baseline",))
            self.assertEqual(
                summary.select(["large", "scaled"], "skip")[1], ("baseline",)
            )
            with self.assertRaises(ValueError):
                summary.select(["large"], "required")
            with self.assertRaises(ValueError):
                summary.select(["large", "large"])

    def test_correct_short_tail(self):
        def item(y):
            return (
                [33, 22],
                np.array([0]),
                np.array([1]),
                np.array([y]),
                np.ones(1, dtype=np.float32),
            )

        plan = [[item(1)] * 4, [item(0)]]
        ds = summary.sampled_objective(plan, np.array([11, 22, 33]))
        np.testing.assert_equal(ds.a, np.full(5, 2))
        np.testing.assert_equal(ds.b, np.full(5, 1))
        np.testing.assert_allclose(ds.weight, [0.25] * 4 + [1.0])
        self.assertAlmostEqual(np.average(ds.y, weights=ds.weight), 0.5)

    def test_config_anchors(self):
        item = (
            [0, 1],
            np.array([0]),
            np.array([1]),
            np.array([0.5]),
            np.ones(1, dtype=np.float32),
        )
        plan = [[item] * 4, [item]]
        sha = summary.job.train.plan_digest([item] * 5)
        original = dict(warm_sha256="warm-file", schedule_sha256="schedule")
        cfg = dict(
            arm="large",
            seed=0,
            warm="warm-file",
            source="schedule",
            steps=2,
            start="start",
            script=summary.digest(summary.batch.__file__),
            sampler=summary.digest(summary.batch.sampling.__file__),
            trainer=summary.digest(summary.job.__file__),
            sha=sha,
            comparisons=5,
            microbatches=5,
            accumulation=4,
            lr_scale=1.0,
        )
        with patch.object(
            summary.job.base, "schedules", return_value=(((5, 5), (10, 10)),)
        ):

            def check(settings, groups=plan):
                summary.check_plan("large", 0, groups, settings, original, "start", sha)

            check(cfg)
            for key in [
                "start",
                "sampler",
                "source",
                "seed",
                "lr_scale",
                "sha",
                "warm",
                "steps",
            ]:
                with self.assertRaises(ValueError):
                    check(dict(cfg, **{key: "incorrect"}))
            with self.assertRaises(ValueError):
                check(cfg, plan[::-1])

    def test_complete_clipping(self):
        with tempfile.TemporaryDirectory() as dest:
            path = Path(dest) / "clip.json"
            self.assertFalse(summary.read_clip(path, 4)["complete"])
            rows = []
            for s in range(3):
                n = 4 + s
                path.write_text(
                    json.dumps(dict(steps=n, clipped=2, median=0.9, p90=2.0))
                )
                rows.append(dict(model="large", seed=s, **summary.read_clip(path, n)))
            stat = summary.pooled_clipping(pd.DataFrame(rows))["large"]
            self.assertTrue(stat["complete"])
            self.assertAlmostEqual(stat["clip_rate"], 6 / 15)
            rows[-1] = dict(model="large", seed=2, **summary.read_clip(path, 7))
            self.assertIsNone(
                summary.pooled_clipping(pd.DataFrame(rows))["large"]["clip_rate"]
            )
            with self.assertRaises(ValueError):
                summary.read_clip(path, 5)

    def test_matched_interaction(self):
        ds = SimpleNamespace(
            split="val",
            ia=np.arange(6),
            ib=np.roll(np.arange(6), 1),
            weight=np.array([3.0, 2.0, 2.0, 1.0, 3.0, 1.0]),
            account=np.array([0, 1, 1, 2, 3, 3]),
            y=np.array([1.0, 0.0, 0.5, 1.0, 1.0, 0.0]),
        )

        def crossfit(x, include_length):
            z = x[ds.ib] - x[ds.ia]
            return dict(
                global_beta=np.ones_like(z), global_loss=np.logaddexp(0, z) - ds.y * z
            )

        cv = SimpleNamespace(val=ds, family=np.arange(6), crossfit=crossfit)
        groups = {"all": np.ones(len(ds.y), bool)}
        multipliers = dict(
            baseline=1.0, double=2.0, large=0.5, scaled=1.5, balanced=1.0
        )
        arms = tuple(multipliers)
        val = {
            (a, q, s): v * (np.arange(6.0) + np.eye(6)[s])
            for q in (1, 2, 3, 4)
            for a, v in multipliers.items()
            for s in summary.SEEDS
        }
        table, values = summary.validation(cv, arms, val, groups)
        with patch.object(summary.study, "DRAWS", 30):
            stats = summary.contrasts(cv, values, arms, groups)
        self.assertEqual(len(table), 11)
        cons = stats.query("metric=='oof'").set_index("comparison")
        self.assertAlmostEqual(
            cons.loc["interaction", "delta"],
            cons.loc["scaled-large", "delta"] - cons.loc["double-baseline", "delta"],
        )
        np.testing.assert_allclose(
            cons.loc["balanced-baseline", ["delta", "account_lo", "account_hi"]].astype(
                float
            ),
            0.0,
        )
        np.testing.assert_allclose(
            stats.query("metric=='shape_var'").delta, 0.0, atol=1e-14
        )
        train = pd.DataFrame(
            [
                dict(model=a, seed=s, sample=k, nll=v)
                for a, v in multipliers.items()
                for s in summary.SEEDS
                for k in ("joint", "full", "own")
            ]
        )
        diff = summary.seed_deltas(arms, train, table)
        self.assertAlmostEqual(
            diff.query("comparison=='interaction'").oof.mean(),
            cons.loc["interaction", "delta"],
        )
        np.testing.assert_allclose(
            diff.query("comparison=='interaction'").train_full, 0.0
        )

    def test_guard(self):
        cv = SimpleNamespace(val=SimpleNamespace(split="test"))
        with self.assertRaises(ValueError):
            summary.inputs(cv, None, None, None, [], [])
        with self.assertRaises(ValueError):
            summary.validation(cv, [], {}, {})


if __name__ == "__main__":
    unittest.main()
