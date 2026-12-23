"""Synthetic checks for no-Kiai threshold selection on disjoint mapsets."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from scripts import cnn_input_threshold_cv as cv  # noqa: E402
from scripts.master_table_fixed180 import fit_beta  # noqa: E402


class ThresholdCVTest(unittest.TestCase):
    def setUp(self):
        self.families = np.arange(60) // 2
        self.val = EvalSet(pd.DataFrame(dict(split="val", player_id=1, player_id_base=1,
                                             beatmap_id=np.arange(60), loss=np.arange(60))), "val")
        rng = np.random.default_rng(42)
        perfect = np.tile(self.val.ids, (3, 1))
        self.grid = {"p2_0.1": perfect + rng.normal(0, 12, perfect.shape),
                     "p2_0.2": perfect + rng.normal(0, 8, perfect.shape), "mean": perfect}

    def test_mapset_selection(self):
        val, families = self.val, self.families
        report = cv.evaluate(val, families, self.grid)
        full, held = report["full_validation"], report["mapset_cv"]
        self.assertEqual(full["best"], "p2_0.2")
        self.assertLess(full["metrics"]["mean"]["nll"], full["metrics"][full["best"]]["nll"])
        self.assertNotIn("mean", held["choices"])
        self.assertEqual(sum(held["choices"].values()), 15)
        self.assertEqual(sum(row["held_pairs"] for row in held["blocks"]), len(val.y))
        for (block, test, fit), row in zip(cv.blocks(val, families), held["blocks"], strict=True):
            self.assertEqual(row["block"], block)
            a = families[np.r_[val.ia[fit], val.ib[fit]]]
            b = families[np.r_[val.ia[test], val.ib[test]]]
            self.assertFalse(np.intersect1d(a, b).size)
            key = row["chosen"]
            d = self.grid[key][0]
            expected = fit_beta(d, val.ia[fit], val.ib[fit], val.y[fit], val.weight[fit])
            self.assertAlmostEqual(expected, row["beta"][key][0], delta=3e-6)

    def test_score_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"seed_{i}.csv" for i in range(3)]
            for seed, path in enumerate(paths):
                table = pd.DataFrame({k: v[seed] for k, v in self.grid.items()})
                table.iloc[::-1].to_csv(path, index_label="beatmap_id")
                meta = dict(seed=seed, arm="no_kiai", training_scale=.1, split="val",
                            coverage=self.val.coverage, scores_sha256=cv.base.digest(path), precision="fp32")
                path.with_suffix(".json").write_text(json.dumps(meta))
            cv.verify_exports(paths, self.val)
            scores = cv.read_grid(paths, self.val.ids)
            for key, values in self.grid.items():
                np.testing.assert_array_equal(values, scores[key])
            paths[1].write_text(paths[0].read_text())
            with self.assertRaisesRegex(ValueError, "mismatched"):
                cv.verify_exports(paths, self.val)


if __name__ == "__main__":
    unittest.main()
