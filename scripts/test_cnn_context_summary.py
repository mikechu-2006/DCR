"""Synthetic validation-only checks for the P4 context summary."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import EvalSet, paired_contrast  # noqa: E402
from scripts import cnn_context_summary as summary  # noqa: E402


class SummaryTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for segment, account, ids in [(1, 1, [1, 2, 3]), (2, 1, [4, 5]), (3, 2, [3, 5])]:
            rows.extend(("val", segment, account, bid, float(bid)) for bid in ids)
        self.val = EvalSet(pd.DataFrame(rows, columns=[
            "split", "player_id", "player_id_base", "beatmap_id", "loss"
        ]), "val")
        self.lengths = np.array([12000, 12000, 12001, 14000, 16000])

    def test_group_boundaries_and_paired_resampling(self):
        masks = summary.group_masks(self.val, self.lengths,
                                    np.array([1, 1, summary.NPS_CUT, 11, 11]))
        self.assertEqual(np.flatnonzero(masks["both_short"]).tolist(), [0])
        self.assertEqual(np.flatnonzero(masks["both_long_high"]).tolist(), [3])
        self.assertEqual(np.flatnonzero(masks["both_long_mixed_density"]).tolist(), [4])
        losses = {a: np.zeros((2, 5)) for a in summary.ARMS}
        losses["E"][0] = [1., 1., 1., 1., -1.]
        actual = summary.group_report(self.val, losses, masks["overall"])["contrasts"]["E-D"]
        ref = paired_contrast(self.val, losses["E"], masks["both_short"])
        for k in ("by_seed", "mean", "ci_95"):
            self.assertEqual(actual[k], ref[k])
        self.assertAlmostEqual(actual["mean"], 3/14)
        mixed = summary.group_report(self.val, losses, masks["both_long_mixed_density"])
        self.assertEqual(mixed["accounts"], 1)
        self.assertEqual(mixed["contrasts"]["E-D"]["ci_95"], [-.5, -.5])

    def test_family_removal_counts_each_comparison_once(self):
        families = np.array([1, 1, 2, 3, 4])
        delta = np.array([.03, .01, -.01, .05, -.04])
        out = summary.family_sensitivity(self.val, delta, families)
        for row in out["most_influential"]:
            keep = families != row["beatmapset_id"]
            mask = keep[self.val.ia] & keep[self.val.ib]
            self.assertAlmostEqual(row["without"], np.average(delta[mask], weights=self.val.weight[mask]))

    def test_reject_incomplete_unpaired_or_modified_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(FileNotFoundError):
                summary.read_results(root, [0], self.val, "split")
            for arm in summary.ARMS:
                directory = root / "0" / arm
                directory.mkdir(parents=True)
                frame = pd.DataFrame(dict(beatmap_id=self.val.ids, n_frames=self.lengths,
                                          score=[1., 2., 3., 5., 4.], score_p02=[2., 1., 3., 5., 4.]))
                path = directory / "val_scores.csv"
                frame.iloc[::-1].to_csv(path, index=False)
                meta = dict.fromkeys((*summary.COMMON, *summary.WARM), "same")
                meta.update(seed=0, arm=arm, split_sha256="split", val_scores_sha256=summary.digest(path),
                            init_sha256=None if arm == "A" else "init",
                            steps=0 if arm == "A" else 2, views=0 if arm == "A" else 100)
                for column, field in summary.READOUTS.items():
                    meta[field] = self.val.evaluate(frame.set_index("beatmap_id")[column].to_dict())
                result = directory / "result.json"
                result.write_text(json.dumps(meta))
            _, _, lengths, _, _ = summary.read_results(root, [0], self.val, "split")
            np.testing.assert_array_equal(lengths, self.lengths)
            for field in ("warm_sha256", "init_sha256", "schedule_sha256", "split_sha256"):
                result.write_text(json.dumps({**meta, field: "other"}))
                with self.assertRaisesRegex(ValueError, field):
                    summary.read_results(root, [0], self.val, "split")
            result.write_text(json.dumps(meta))
            path.write_text(path.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "digest"):
                summary.read_results(root, [0], self.val, "split")


if __name__ == "__main__":
    unittest.main()
