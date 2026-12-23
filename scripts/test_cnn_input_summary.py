"""Synthetic checks for validation-only paired CNN feature analysis."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from scripts import cnn_input_summary as report  # noqa: E402


class InputSummaryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.od = self.root / "od.csv"
        self.features = self.root / "features.csv"
        self.features.write_text("synthetic")
        for setting in ("MANIFEST", "SPLIT"):
            mocked = patch.object(report.base.data, setting, self.root / setting)
            mocked.start()
            self.addCleanup(mocked.stop)
        report.base.data.SPLIT.write_text("development")
        self.val = EvalSet(pd.DataFrame(
            [("val", i, base, chart, float(chart))
             for i, base, charts in [(1, 1, [1, 2, 3]), (2, 1, [3, 4, 5]), (3, 2, [1, 5])]
             for chart in charts],
            columns=["split", "player_id", "player_id_base", "beatmap_id", "loss"]), "val")
        od = pd.DataFrame(dict(beatmap_id=self.val.ids, checksum=list("abcde"), od=[6, 6, 8, 7, 7], split="val"))
        od.iloc[::-1].to_csv(self.od, index=False)
        od[["beatmap_id", "checksum"]].to_csv(report.base.data.MANIFEST, index=False)
        for seed in (0, 1):
            for idx, arm in enumerate(report.exp.ARMS):
                directory = self.root / str(seed) / arm
                directory.mkdir(parents=True)
                scores = np.array([1., 2., 5., 3., 4.]) + .05*idx*np.array([0., seed, 0., 1., -1.])
                frame = pd.DataFrame(dict(beatmap_id=self.val.ids, n_frames=[11000, 12000, 12100, 14000, 14500],
                                          score=scores, score_p02=scores**2)).set_index("beatmap_id")
                path = directory / "val_scores.csv"
                frame.iloc[::-1].to_csv(path)
                row = dict.fromkeys(report.COMMON, "shared")
                steps, views = report.base.data.SCHEDULES[seed][0]
                row.update(seed=seed, arm=arm, split_sha256=report.base.digest(report.base.data.SPLIT),
                           od_sha256=report.base.digest(self.od), precision="bf16", budget=100000,
                           max_frames=report.exp.MAX_FRAMES, od_slope=.3 if arm == "od_head" else 0.,
                           init_sha256=f"init{seed}", schedule_sha256=f"plan{seed}", steps=steps, views=views,
                           val_scores_sha256=report.base.digest(path))
                for name, field in report.base.READOUTS.items():
                    row[field] = self.val.evaluate(frame[name].to_dict())
                (directory / "result.json").write_text(json.dumps(row))

    def test_group_reports_and_od_pairs(self):
        self.assertCountEqual(report.CONTRASTS, [
            *((arm, "full") for arm in report.exp.ARMS if arm != "full"),
            ("no_scroll_kiai", "no_kiai"), ("no_scroll_kiai", "no_scroll"),
            ("no_scroll", "no_sv"), ("no_scroll", "no_sv_change"),
            ("od_input", "od_head"), ("od_both", "od_input"), ("od_both", "od_head"),
        ])
        features = (np.array([2, 3, 6, 11, 12]), np.array([1, 1, 2, 3, 4]))
        with patch.object(report.base, "development_rows", return_value=self.val.rows), \
                patch.object(report.base, "validation_set", return_value=self.val), \
                patch.object(report.base, "validation_features", return_value=features):
            res = report.summarize(self.root, self.od, self.features, [0, 1])
        for readout in res["readouts"].values():
            groups = readout["groups"]
            self.assertEqual(groups["same_od"]["pairs"], 2)
            self.assertEqual(groups["different_od"]["pairs"], 5)
            self.assertEqual(groups["same_od"]["accounts"], 1)
            self.assertAlmostEqual(groups["same_od"]["share"] + groups["different_od"]["share"], 1)
            for a, b in report.CONTRASTS:
                expected = [x["nll"]-y["nll"] for x, y in zip(readout["by_seed"][a], readout["by_seed"][b])]
                row = groups["overall"]["contrasts"][f"{a}-{b}"]
                np.testing.assert_allclose(row["by_seed"], expected, atol=1e-12)
                self.assertAlmostEqual(row["mean"], np.mean(expected))

    def test_intervals_match_original_account_bootstrap(self):
        rng = np.random.default_rng(417)
        losses = {arm: rng.normal(size=(3, len(self.val.y))) for arm in report.exp.ARMS}
        mask = report.masks_for_od(self.val, self.od)["different_od"]
        actual = report.group_report(self.val, losses, mask)
        _, codes = np.unique(self.val.account[mask], return_inverse=True)
        subset = SimpleNamespace(account=codes, weight=self.val.weight[mask])
        for a, b in [("od_input", "od_head"), ("no_scroll", "full"), ("no_scroll_kiai", "no_kiai")]:
            delta = (losses[a]-losses[b])[:, mask]
            expected = report.base.paired_contrast(subset, delta, np.zeros(len(codes), dtype=bool))
            for field in ("mean", "by_seed", "ci_95"):
                np.testing.assert_allclose(actual["contrasts"][f"{a}-{b}"][field], expected[field], atol=1e-12)

    def test_mismatch_detection(self):
        path = self.root / "0/od_input/result.json"
        original = path.read_text()
        for field in ("arm", "seed", "od_sha256", "val_scores_sha256", "scaler", *report.PAIRED):
            path.write_text(json.dumps({**json.loads(original), field: "unexpected"}))
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.read_results(self.root, [0], self.val, self.od)
            path.write_text(original)
        od = pd.read_csv(self.od)
        od.loc[0, "checksum"] = "other"
        od.to_csv(self.od, index=False)
        with self.assertRaisesRegex(ValueError, "OD table"):
            report.masks_for_od(self.val, self.od)


if __name__ == "__main__":
    unittest.main()
