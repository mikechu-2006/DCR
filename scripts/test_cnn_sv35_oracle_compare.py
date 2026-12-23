"""Pair weights, score centering and validation-only Oracle contrasts."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import cnn_sv35_oracle_compare as compare


class OracleCompareTests(unittest.TestCase):
    def test_continue_reuses_hard_reference(self):
        stages = compare.PHASES["extended"]
        keys = {f"{a}_{s}" for s in stages for a in compare.arms_at(s)}
        contrasts = compare.pairs(stages)
        self.assertEqual(len(keys), 8)
        self.assertEqual(len(set(contrasts)), 16)
        self.assertTrue(all(a in keys and b in keys for a, b in contrasts))
        for a in ["soft", "mse"]:
            self.assertIn((f"{a}_continue", "bt_joint"), contrasts)
            self.assertIn((f"{a}_joint", f"{a}_continue"), contrasts)

    def setUp(self):
        # 0 wins 1/4 against 1, with one separate edge from 1 to chart 2.
        self.full = compare.ctrl.coverage.Comparisons(
            np.array([0, 0, 0, 0, 1]),
            np.array([1, 1, 1, 1, 2]),
            np.array([0.0, 1.0, 1.0, 1.0, 1.0]),
            np.full(5, 2.0),
        )
        self.core = np.array([True, True, False])
        self.teacher = np.array([0.0, np.log(3), 2.0])
        self.counts = np.array([4, 5, 1])
        self.student = np.array([1.0, 0.0, -3.0])

    def metrics(self, student, teacher):
        q, r, _ = compare.teacher_targets(self.full, teacher, self.core)
        return compare.fit_metrics(
            self.full, (teacher, self.core, q, r, self.counts), student
        )

    def test_stationarity_implies_equal_full_bce_for_any_student(self):
        q, r, info = compare.teacher_targets(self.full, self.teacher, self.core)
        np.testing.assert_allclose(q, [0.75, 0.75, 0.75, 0.75, 1.0])
        self.assertEqual(info["separated"], 1)
        self.assertAlmostEqual(info["separated_mass"], 0.2)
        np.testing.assert_allclose(r, 0.0, atol=1e-14)
        for scores in (self.student, -self.student, self.teacher):
            stats, _ = self.metrics(scores, self.teacher)
            self.assertAlmostEqual(stats["soft_minus_hard"], 0.0)
            self.assertAlmostEqual(stats["train"], self.full.loss_gradient(scores)[0])

    def test_imperfect_teacher_retains_linear_correction(self):
        wrong = np.zeros(3)
        stats, _ = self.metrics(self.student, wrong)
        self.assertAlmostEqual(stats["soft_minus_hard"], -0.2)

    def test_record_mass_and_global_shift(self):
        np.testing.assert_allclose(
            compare.endpoint_mass(self.full, 1.0, 3), self.counts
        )
        stats, groups = self.metrics(self.student, self.teacher)
        shifted, other = self.metrics(self.student + 7, self.teacher)
        for key in ("train", "mse", "mae", "soft_bce"):
            self.assertAlmostEqual(stats[key], shifted[key])
        self.assertAlmostEqual(stats["offset"] + 7, shifted["offset"])
        self.assertAlmostEqual(
            stats["mse"] + stats["offset"] ** 2, stats["uncentered_mse"]
        )
        np.testing.assert_allclose(pd.DataFrame(groups).mse, pd.DataFrame(other).mse)
        frame = pd.DataFrame(groups).set_index("group")
        self.assertGreater(frame.loc["outside", "mse"], 0)
        self.assertAlmostEqual(
            frame.loc[["core", "outside"], "mse_contribution"].sum(), stats["mse"]
        )

    def test_exposure_bins_partition_all_error(self):
        full = compare.ctrl.coverage.Comparisons(
            np.array([0, 1, 2]),
            np.array([3, 3, 3]),
            np.array([0.0, 1.0, 0.5]),
            np.array([10.0, 40.0, 156.0]),
        )
        counts = compare.endpoint_mass(full, 1.0, 4)
        core = np.ones(4, dtype=bool)
        scores = np.zeros(4)
        q, r, _ = compare.teacher_targets(full, scores, core)
        stats, groups = compare.fit_metrics(
            full, (scores, core, q, r, counts), np.arange(4.0)
        )
        bins = (
            pd.DataFrame(groups)
            .set_index("group")
            .loc[["1_5", "6_20", "21_100", "101_plus"]]
        )
        np.testing.assert_array_equal(bins.records, [5, 20, 78, 103])
        self.assertAlmostEqual(bins.mse_contribution.sum(), stats["mse"])
        self.assertAlmostEqual(bins.train @ bins.share, stats["train"])
        self.assertAlmostEqual(bins.bias @ bins.share, 0)

    def test_reject_other_splits_and_incomplete_manifests(self):
        with self.assertRaises(ValueError):
            compare.analyze(
                SimpleNamespace(val=SimpleNamespace(split="wrong")),
                None,
                None,
                compare.STAGES,
            )
        with TemporaryDirectory() as root:
            path = Path(root)
            compare.job.train.dump(path / "result.json", dict(config={}, files={}))
            with self.assertRaises(ValueError):
                compare.read_endpoint(None, None, None, path)
            compare.job.train.dump(
                path / "result.json",
                dict(
                    config={},
                    files={"train_scores.csv": "wrong", "val_scores.csv": "wrong"},
                ),
            )
            for key in ("train", "val"):
                (path / f"{key}_scores.csv").write_text("bad scores")
            with self.assertRaises(ValueError):
                compare.read_endpoint(None, None, None, path)

    def test_seed_average_and_conditional_sensitivity(self):
        ds = SimpleNamespace(
            ia=np.array([0, 2, 4]),
            ib=np.array([1, 3, 5]),
            account=np.arange(3),
            weight=np.ones(3),
        )
        cv = SimpleNamespace(val=ds, family=np.arange(6))
        details = []
        values = {}
        for arm, score in zip(compare.ARMS, (0.5, 0.6, 0.45), strict=True):
            key = f"{arm}_warm"
            values[key] = dict(oof=np.full(3, score), raw=np.full(3, score + 0.01))
            for seed in compare.SEEDS:
                details.append(
                    dict(
                        model=key,
                        seed=seed,
                        train=0.5,
                        mse=0.6,
                        raw=score + 0.01,
                        oof=score,
                    )
                )
        with patch.object(compare.study, "DRAWS", 20):
            frame = compare.contrasts(cv, ("warm",), values, pd.DataFrame(details))
        row = frame.query(
            "model=='mse_warm' and reference=='bt_warm' and metric=='oof'"
        ).iloc[0]
        for k in (
            "delta",
            "delta_0",
            "delta_1",
            "delta_2",
            "account_lo",
            "account_hi",
            "min",
            "max",
            "raw_gap_delta",
        ):
            self.assertAlmostEqual(row[k], 0.1)
        self.assertEqual(len(compare.pairs(compare.STAGES)), 9)


if __name__ == "__main__":
    unittest.main()
