"""Validation-only synthetic checks for the matched fixed-query follow-up."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from scripts import cnn_context_fixed_summary as fixed  # noqa: E402


class FixedSummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "fixed"
        self.reference = Path(temp.name) / "reference"
        self.split = Path(temp.name) / "split"
        self.split.write_text("synthetic")
        self.rows = pd.DataFrame(
            [("val", seg, account, chart, float(chart))
             for seg, account, charts in [(1, 1, [1, 2, 3]), (2, 1, [4, 5]), (3, 2, [3, 5])]
             for chart in charts],
            columns=["split", "player_id", "player_id_base", "beatmap_id", "loss"])
        self.val = EvalSet(self.rows, "val")
        for seed in (0, 1):
            for arm, values in {
                "A": [1., 2., 5., 3., 4.], "G0": [2., 1., 3., 4., 5.],
                "G16": [1., 2., 3., 5., 4.], "G60": [1., 2., 3., 5., 4.1 + seed],
                "G": [1., 2., 3., 5., 4.1]
            }.items():
                folder = (self.reference if arm == "G" else self.root) / str(seed) / arm
                folder.mkdir(parents=True)
                frame = pd.DataFrame(dict(beatmap_id=self.val.ids, n_frames=[12000, 12000, 12001, 14000, 16000],
                                          score=values, score_p02=np.square(values)))
                path = folder / "val_scores.csv"
                frame.iloc[::-1].to_csv(path, index=False)
                row = dict.fromkeys((*fixed.COMMON, *fixed.base.WARM), "same")
                row.update(seed=seed, arm=arm, split_sha256=fixed.base.digest(self.split),
                           warm_budget=100000, budget=50000, val_scores_sha256=fixed.base.digest(path),
                           init_sha256=None if arm == "A" else f"init{seed}",
                           steps=0 if arm == "A" else 890, views=0 if arm == "A" else 50003)
                if arm != "A":
                    row["checkpoint_sha256"] = f"original{seed}" if arm in ("G", "G60") else arm
                if arm != "G":
                    row.update(fixed_train_sha256="fixed", reference_checkpoint_sha256=f"original{seed}")
                for name, field in fixed.base.READOUTS.items():
                    row[field] = self.val.evaluate(frame.set_index("beatmap_id")[name].to_dict())
                (folder / "result.json").write_text(json.dumps(row))

    def test_rescored_reference_and_paired_groups(self):
        features = np.array([1, 1, 1, 11, 11]), np.array([1, 1, 2, 3, 4])
        with patch.object(fixed.base, "development_rows", return_value=self.rows), \
                patch.object(fixed.base, "validation_set", return_value=self.val), \
                patch.object(fixed.base.data, "SPLIT", self.split), \
                patch.object(fixed.base, "validation_features", return_value=features):
            result = fixed.summarize(self.root, self.reference, [0, 1])
        self.assertEqual(result["runs"][0]["reference"]["score"]["max_abs_score_change"], 0.)
        self.assertAlmostEqual(result["runs"][1]["reference"]["score"]["max_abs_score_change"], 1.)
        self.assertEqual(result["primary"], ["score/overall/G60-G0", "score/overall/G60-G16"])
        for readout in result["readouts"].values():
            self.assertEqual(set(readout["leave_one_mapset_out"]), {"G60-G0", "G60-G16"})
            group = readout["groups"]["overall"]
            self.assertEqual((group["accounts"], group["pairs"]), (2, 5))
            self.assertEqual(readout["groups"]["both_long_mixed_density"]["pairs"], 1)
            self.assertEqual(len(group["contrasts"]), 5)
            for a, b in fixed.CONTRASTS:
                expected = [x["nll"] - y["nll"] for x, y in zip(readout["by_seed"][a], readout["by_seed"][b])]
                actual = group["contrasts"][f"{a}-{b}"]
                np.testing.assert_allclose(actual["by_seed"], expected, atol=1e-12)
                self.assertAlmostEqual(actual["mean"], np.mean(expected))
            self.assertNotEqual(group["contrasts"]["G60-G16"]["by_seed"][1], 0.)

    def test_reject_mismatched_reuse_or_training(self):
        def read():
            fixed.read_results(self.root, self.reference, [0], self.val, fixed.base.digest(self.split))

        for arm, key in [("G60", "checkpoint_sha256"), ("G0", "reference_checkpoint_sha256"),
                         ("G16", "precision"), ("G0", "max_frames"), ("G16", "init_sha256"),
                         ("G60", "fixed_train_sha256"), ("A", "warm_sha256"), ("G", "schedule_sha256")]:
            path = (self.reference if arm == "G" else self.root) / "0" / arm / "result.json"
            text = path.read_text()
            path.write_text(json.dumps({**json.loads(text), key: "other"}))
            with self.subTest(arm=arm, key=key), self.assertRaises(ValueError):
                read()
            path.write_text(text)
        path = self.reference / "0/G/val_scores.csv"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "digest"):
            read()


if __name__ == "__main__":
    unittest.main()
