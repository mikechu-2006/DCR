"""Synthetic P4 fixtures for the paired frozen OD heads."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_od_local_summary as summary, test_cnn_rf_summary as fixtures  # noqa: E402


class LocalSummaryTest(unittest.TestCase):
    def setUp(self):
        f = fixtures.RFSummaryTest()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.fixture = f
        f.mock(summary, "OUTPUT", f.root / "od_local")
        f.mock(summary.head, "OUTPUT", f.root / "od_head")
        f.mock(summary.head.rf.old, "OD_TABLE", f.od)
        f.mock(summary.head.rf.old, "OD_DIGEST", summary.base.digest(f.od))
        f.mock(summary.base.data, "RUN_DIR", f.root)
        (f.root / "val_features.csv").write_text("fixture")
        z = pd.read_csv(f.od, index_col="beatmap_id").od - 7.
        for seed in summary.base.SEEDS:
            f.write(seed, "S", "warm")
            path = f.root / str(seed) / "S" / "warm"
            source = summary.head.OUTPUT / str(seed)
            source.parent.mkdir(exist_ok=True)
            path.rename(source)
            row = json.loads((source / "result.json").read_text())
            row.update(od_input="head", od_slope=.05)
            summary.base.dump(source / "result.json", row)
            frame = pd.read_csv(source / "val_scores.csv", index_col="beatmap_id", float_precision="round_trip")
            for arm in summary.ARMS:
                target = summary.OUTPUT / str(seed) / arm
                target.mkdir(parents=True)
                values = frame.copy()
                # B has exactly the same predictions as A. C changes individual slopes.
                values["score"] += z * (.08 if arm in "AB" else f.rng.normal(size=6)*.1)
                values.to_csv(target / "val_scores.csv")
                (target / "final.pt").write_text(f"{seed} {arm}")
                entry = dict(row, arm=arm, alpha=.13, steps=35, views=2281, source_sha256=row["checkpoint_sha256"],
                             schedule_sha256=f"continuation_{seed}",
                             val_scores_sha256=summary.base.digest(target / "val_scores.csv"),
                             checkpoint_sha256=summary.base.digest(target / "final.pt"))
                for key, ds in f.data.items():
                    entry[key] = ds.evaluate(values.score.to_dict())
                summary.base.dump(target / "result.json", entry)

    def test_matched_and_fixed_scale(self):
        result = summary.summarize()
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["split"], "val")
        for name, row in result["readouts"].items():
            groups = row["groups"]
            overall = groups["overall"]
            self.assertEqual(overall["C-A"]["pairs"], len(self.fixture.data[name].y))
            self.assertEqual(overall["C-A"]["pairs"], groups["same_od"]["C-A"]["pairs"] +
                             groups["different_od"]["C-A"]["pairs"])
            self.assertGreater(groups["both_long_high"]["B-A"]["accounts"], 0)
            self.assertEqual(overall["B-A"]["ci_95"], [0., 0.])
            self.assertAlmostEqual(row["same_od_fixed_A_beta"]["A-od_head"]["mean"], 0.)
            self.assertEqual(set(row["leave_one_mapset_out"]), set(overall))
            np.testing.assert_allclose(overall[summary.INTERACTION]["by_seed"], np.subtract(
                overall["E-D"]["by_seed"], overall["C-A"]["by_seed"]), atol=1e-12)
            for a, b in summary.PAIRS:
                key = f"{a}-{b}"
                self.assertAlmostEqual(overall[key]["mean"], row["means"][a]["nll"]-row["means"][b]["nll"])
                np.testing.assert_allclose(overall[key]["by_seed"], [
                    u["nll"]-v["nll"] for u, v in zip(row["by_seed"][a], row["by_seed"][b], strict=True)
                ], atol=1e-12)

    def test_reject_mismatched_or_corrupt_runs(self):
        path = summary.OUTPUT / "0/C/result.json"
        row = json.loads(path.read_text())
        for field in ("seed", "arm", "steps", "views", "source_sha256", "schedule_sha256", "scaler",
                      "split_sha256", "cache_sha256", "od_sha256", "checkpoint_sha256", "val_scores_sha256"):
            summary.base.dump(path, {**row, field: "changed"})
            with self.assertRaisesRegex(ValueError, field):
                summary.summarize()
        summary.base.dump(path, dict(row, alpha=-.2))
        with self.assertRaisesRegex(ValueError, "alpha"):
            summary.summarize()
        summary.base.dump(path, dict(row, dan=dict(row["dan"], nll=.0001)))
        with self.assertRaisesRegex(ValueError, "dan/nll"):
            summary.summarize()


if __name__ == "__main__":
    unittest.main()
