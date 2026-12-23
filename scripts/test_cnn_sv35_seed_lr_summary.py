"""Check LR settings, artifact validation, references, and mixed-seed aggregation."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from scripts import cnn_sv35_seed_lr_summary as summary


class LearningRateTests(unittest.TestCase):
    def test_rates(self):
        n = 3554
        ref = summary.rates("baseline", n)
        np.testing.assert_allclose(summary.rates("double", n), 2 * ref)
        np.testing.assert_allclose(summary.rates("half", n), ref / 2)
        self.assertAlmostEqual(ref.max(), 1.0)
        self.assertAlmostEqual(ref[-1], 0.1)
        for arm, val in (("fresh", 0.1), ("cold", 0.03), ("hot", 0.3)):
            np.testing.assert_allclose(summary.rates(arm, n), val)
        anneal = summary.rates("anneal", n)
        self.assertAlmostEqual(anneal.mean(), 0.1)
        self.assertAlmostEqual(anneal[0], 0.19)
        self.assertAlmostEqual(anneal[-1], 0.01)
        self.assertTrue(np.all(np.diff(anneal) < 0.0))

    def test_starts(self):
        starts = dict(start="H60", latest="adam")
        warm = dict(start="S")
        for a, b in summary.pairs(summary.STAGES["all"]):
            cfg = summary.expected_config(a, starts, warm, "draws", 3554, 199983)
            self.assertEqual(cfg["intermediate"], [888, 1777, 2666])
            if a in ("half", "double"):
                self.assertEqual(b, "baseline")
                self.assertEqual(cfg["start"], "S")
                self.assertNotIn("latest", cfg)
            else:
                self.assertEqual(b, "fresh")
                self.assertEqual(cfg["latest"], "adam")
            summary.match_config(
                dict(cfg, average_multiplier=cfg["average_multiplier"] + 1e-15), cfg
            )
            for k, v in (
                ("start", "x"),
                ("sha", "x"),
                ("last_multiplier", 0.7),
                ("average_multiplier", 0.7),
                ("intermediate", [1, 2, 3]),
                ("trainer", "bad"),
            ):
                with self.assertRaises(ValueError):
                    summary.match_config(dict(cfg, **{k: v}), cfg)

    def test_manifest(self):
        cfg = dict(arm="hot", intermediate=[3, 6, 9])
        with tempfile.TemporaryDirectory() as dst:
            path = Path(dst)
            row = dict(config=cfg, files={})
            for f in summary.manifest_files("hot", cfg["intermediate"]):
                dest = path / f
                dest.parent.mkdir(exist_ok=True)
                dest.write_text(f)
                row["files"][f] = summary.digest(dest)
            record = path / "result.json"
            record.write_text(json.dumps(row))
            self.assertEqual(summary.validate_manifest(path, cfg), row)
            (path / "step6/val_scores.csv").write_text("corrupted")
            with self.assertRaises(ValueError):
                summary.validate_manifest(path, cfg)
            del row["files"]["step6/val_scores.csv"]
            record.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                summary.validate_manifest(path, cfg)

    def test_holdout_guard(self):
        cv = SimpleNamespace(val=SimpleNamespace(split="test"))
        with self.assertRaises(ValueError):
            summary.validation(cv, {}, [])
        with self.assertRaises(ValueError):
            summary.read_inputs(cv, None, None, None, [])

    def test_same_scores_identical_summary(self):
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

        cv = SimpleNamespace(
            val=ds,
            family=np.arange(6),
            crossfit=crossfit,
            masks={
                k: np.ones(len(ds.y), bool) for k in ("all", "both_long", "zero", "LL")
            },
        )
        arms = summary.STAGES["all"]
        val = {
            (a, q, s): np.arange(6.0) + np.eye(6)[s]
            for q in (1, 2, 3, 4)
            for a in arms
            for s in summary.SEEDS
        }
        table, values = summary.validation(cv, val, arms)
        self.assertEqual(len(table), 4 * (1 + 4 * 6))
        reported = summary.contrasts(cv, values, arms)
        self.assertEqual(len(reported), len(summary.METRICS) * 5)
        for key in ("delta", "account_lo", "account_hi", "min", "max"):
            np.testing.assert_allclose(reported[key], 0.0, atol=1e-14)
        train = pd.DataFrame(
            [
                dict(model=a, seed=s, sample=k, nll=s * 0.01)
                for a in arms
                for s in summary.SEEDS
                for k in ("joint", "full", "fresh")
            ]
        )
        diff = summary.differences(table, train, arms)
        self.assertEqual(len(diff), 15)
        np.testing.assert_allclose(
            diff.drop(columns=["model", "reference", "seed"]), 0.0
        )
        self.assertTrue((table.oof_gain > 0.0).all())


if __name__ == "__main__":
    unittest.main()
