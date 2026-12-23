"""Run with python scripts/test_cnn_history_eval.py, using only released data."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr.cnn_history_eval import ARMS, SEEDS, EvalSet, paired_contrast, summarize  # noqa: E402


def toy_records():
    rows = []
    for part in ("val", "test"):
        for segment, account, losses in [(10, 1, [1, 2, 2]), (11, 1, [1, 2]), (20, 2, [2, 1])]:
            for chart, value in enumerate(losses, start=1):
                rows.append((part, segment, account, chart, value))
    return pd.DataFrame(rows, columns=["split", "player_id", "player_id_base", "beatmap_id", "loss"])


class TestEvaluation(unittest.TestCase):
    def test_report_regression(self):
        records = pd.read_csv(ROOT / "results/report/evaluation_records.csv.gz")
        manifest = pd.read_csv(ROOT / "manifests/report_charts.csv.gz")
        rows = records[records.beatmap_id.isin(manifest.beatmap_id)]
        scores = pd.read_csv(ROOT / "results/report/chart_scores.csv")
        val, test = EvalSet(rows, "val"), EvalSet(rows, "test")
        self.assertEqual((len(val.y), len(test.y)), (96098, 838959))
        self.assertEqual(test.coverage["comparable_accounts"], 4309)
        v = val.evaluate(scores[scores.split == "val"].set_index("beatmap_id").dcr_16.to_dict(), full=True)
        self.assertAlmostEqual(v["beta"], 0.91953699284, places=6)
        t = test.evaluate(scores[scores.split == "test"].set_index("beatmap_id").dcr_16.to_dict(),
                          beta=v["beta"], full=True, pair_beta=v["pair_beta"])
        self.assertAlmostEqual(t["nll"], 0.53332668837, places=8)
        self.assertAlmostEqual(t["pair_nll"], 0.53235922836, places=8)
        self.assertAlmostEqual(t["acc_record"], 0.73946726554, places=8)
        self.assertAlmostEqual(t["spearman_lw"], 0.63655169741, places=8)

    def test_ties_coverage_and_no_test_fit(self):
        records = toy_records()
        test = EvalSet(records, "test")
        d = {1: 0, 2: 1, 3: 1}
        out = test.evaluate(d, beta=1.0)
        self.assertAlmostEqual(out["acc_record"], 5 / 7)
        expected = (4 * np.logaddexp(0, -1) + 2 * np.logaddexp(0, 1) + np.log(2)) / 7
        self.assertAlmostEqual(out["nll"], expected)
        for kw in ({}, {"beta": -1}, {"beta": 1, "full": True}):
            with self.assertRaises(ValueError):
                test.evaluate(d, **kw)
        for bad in ({1: 0, 2: 1}, {**d, 4: 0}, {**d, 2: np.nan}):
            with self.assertRaises(ValueError):
                test.evaluate(bad, 1.0)
        with self.assertRaises(ValueError):
            EvalSet(pd.concat([records, records]), "val")

    def test_paired_account_bootstrap_and_seed_mean(self):
        test = EvalSet(toy_records(), "test")
        # The two segments of account 1 have total weight 5, account 2 has 2.
        losses = np.array([1., 1., 1., 1., -1.])
        deltas = np.stack([losses, losses / 2, losses * 1.5])
        out = paired_contrast(test, deltas, np.array([True, True, True, True, False]))
        self.assertAlmostEqual(out["mean"], 3 / 7)
        self.assertEqual(out["ci_95"], [-1., 1.])
        self.assertEqual(out["both_le_120s"]["mean"], 1.)
        self.assertEqual(out["any_gt_120s"]["mean"], -1.)

    def test_matrix_requires_every_endpoint_and_selects_on_val(self):
        records = toy_records()
        val, test = EvalSet(records, "val"), EvalSet(records, "test")
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            with self.assertRaises(FileNotFoundError):
                summarize(run, val, test)
            for seed in SEEDS:
                for arm in ARMS:
                    path = run / str(seed) / "joint" / arm
                    path.mkdir(parents=True)
                    for part in ("val", "test"):
                        # C wins on val and loses to B on test.
                        best = "C" if part == "val" else "B"
                        values = [0., 1., 1.] if arm == best else [1., 0., 0.]
                        df = pd.DataFrame({"beatmap_id": [1, 2, 3], "score": values,
                                           "n_frames": [11999, 12000, 12001]})
                        df.to_csv(path / f"{part}_scores.csv", index=False)
            summary = summarize(run, val, test)
            json.dumps(summary, allow_nan=False)
            self.assertEqual(summary["primary"], "C-A")
            self.assertEqual(summary["contrasts"]["B-A"]["both_le_120s"]["pairs"], 3)
            self.assertLess(summary["models"]["B"][0]["test"]["nll"],
                            summary["models"]["C"][0]["test"]["nll"])


if __name__ == "__main__":
    unittest.main()
