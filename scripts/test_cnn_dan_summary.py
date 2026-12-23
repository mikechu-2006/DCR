"""Check the paired 96.5% and all-pair reports without using the outer test split."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from scripts import cnn_dan_summary as report  # noqa: E402


class DanSummaryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.od, self.features = self.root / "od.csv", self.root / "features.csv"
        self.features.write_text("mock")
        for setting in ("SPLIT", "MANIFEST"):
            mock = patch.object(report.base.data, setting, self.root / setting)
            mock.start()
            self.addCleanup(mock.stop)
        report.base.data.SPLIT.write_text("development")
        rows = [("val", i, account, chart, np.log(.05 if chart in failed else .02))
                for i, account, failed, charts in [(1, 1, (2, 4, 6), range(1, 7)), (2, 1, (3, 5), range(2, 6)),
                                                    (3, 2, (4, 5), range(1, 6)), (4, 3, (5,), (1, 2, 5))]
                for chart in charts]
        self.val = EvalSet(pd.DataFrame(rows, columns=[
            "split", "player_id", "player_id_base", "beatmap_id", "loss"]), "val")
        self.dan = report.target_set(self.val)
        self.datasets = dict(dan=self.dan, validation=self.val)
        od = pd.DataFrame(dict(beatmap_id=self.val.ids, checksum=list("abcdef"),
                               od=[7, 7, 8, 9, 9, 9], split="val"))
        od.iloc[::-1].to_csv(self.od, index=False)
        od[["beatmap_id", "checksum"]].to_csv(report.base.data.MANIFEST, index=False)
        mock = patch.object(report.exp, "OD_DIGEST", report.base.digest(self.od))
        mock.start()
        self.addCleanup(mock.stop)
        self.families = np.array([1, 1, 2, 3, 4, 4])
        rng = np.random.default_rng(13)
        for seed in (0, 1):
            for power, arm in report.VARIANTS.values():
                folder = self.root / f"p{power}" / str(seed) / arm
                folder.mkdir(parents=True)
                path = folder / "val_scores.csv"
                frame = pd.DataFrame(dict(beatmap_id=self.val.ids,
                                          n_frames=[11000, 12000, 12100, 13400, 14000, 14200],
                                          score=np.arange(6) + rng.normal(0., 1., 6))).set_index("beatmap_id")
                frame.iloc[::-1].to_csv(path)
                checkpoint = folder / "final.pt"
                checkpoint.write_text(f"{power},{arm},{seed}")
                steps, views = report.base.data.SCHEDULES[seed][0]
                row = dict.fromkeys(report.COMMON, "shared")
                row.update(seed=seed, power=power, arm=arm, target=.965, scale=.4,
                           precision="bf16", budget=100000, max_frames=report.exp.MAX_FRAMES,
                           split_sha256=report.base.digest(report.base.data.SPLIT), od_sha256=report.exp.OD_DIGEST,
                           init_sha256=f"init{seed}", schedule_sha256=f"plan{seed}", steps=steps, views=views,
                           val_scores_sha256=report.base.digest(path), checkpoint_sha256=report.base.digest(checkpoint),
                           od_slope=.3 if arm in ("od_both", "od_head") else 0.)
                for key, dataset in self.datasets.items():
                    row[key] = dataset.evaluate(frame.score.to_dict())
                (folder/"result.json").write_text(json.dumps(row))

    def test_reports(self):
        self.assertEqual(report.exp.POWERS, (2,))
        self.assertEqual(report.exp.SCALES, {2: .4})
        self.assertEqual(len(set(report.CONTRASTS)), 15)
        self.assertEqual(len(report.CONTRASTS), 15)
        for arm in report.exp.ARMS:
            if arm != "base":
                self.assertIn((f"p2_{arm}", "p2_base"), report.CONTRASTS)
        features = np.array([2., 5., 3., 13., 11., 11.]), self.families
        with patch.object(report.base, "development_rows", return_value=self.val.rows), \
                patch.object(report.base, "validation_set", return_value=self.val), \
                patch.object(report.base, "validation_features", return_value=features):
            result = report.summarize(self.root, self.od, self.features, [0, 1])
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["primary"], "dan/overall")
        self.assertEqual(result["seeds"], [0, 1])
        self.assertLess(len(self.dan.y), len(self.val.y))
        for key, readout in result["readouts"].items():
            dataset = self.datasets[key]
            groups = readout["groups"]
            self.assertEqual(groups["overall"]["pairs"], len(dataset.y))
            self.assertEqual(groups["same_od"]["pairs"] + groups["different_od"]["pairs"], len(dataset.y))
            self.assertAlmostEqual(groups["same_od"]["share"] + groups["different_od"]["share"], 1.)
            self.assertEqual(len(readout["leave_one_mapset_out"]), 15)
            for a, b in report.CONTRASTS:
                by_seed = readout["by_seed"]
                diff = [r["nll"]-s["nll"] for r, s in zip(by_seed[a], by_seed[b], strict=True)]
                item = groups["overall"]["contrasts"][f"{a}-{b}"]
                np.testing.assert_allclose(item["by_seed"], diff, atol=1e-12)
                self.assertAlmostEqual(item["mean"], np.mean(diff))
                self.assertAlmostEqual(groups["overall"]["nll"][a], readout["means"][a]["nll"])
        self.assertNotEqual(result["readouts"]["dan"]["by_seed"]["p2_base"][0]["beta"],
                            result["readouts"]["validation"]["by_seed"]["p2_base"][0]["beta"])

    def test_paired_intervals_and_mapsets(self):
        *_, losses = report.read_results(self.root, [0, 1], self.datasets, self.od)
        for name, data in self.datasets.items():
            mask = report.masks_for_od(data, self.od)["different_od"]
            actual = report.group_report(data, losses[name], mask)
            _, codes = np.unique(data.account[mask], return_inverse=True)
            subset = SimpleNamespace(account=codes, weight=data.weight[mask])
            for a, b in (("p2_od_input", "p2_od_head"), ("p2_no_tempo", "p2_no_bpm"),
                         ("p2_no_phase", "p2_no_bar")):
                delta = np.subtract(losses[name][a], losses[name][b])
                expect = report.base.paired_contrast(subset, delta[:, mask], np.zeros(len(codes), dtype=bool))
                for field in ("mean", "by_seed", "ci_95"):
                    np.testing.assert_allclose(actual["contrasts"][f"{a}-{b}"][field], expect[field], atol=1e-12)
                sensitive = report.base.family_sensitivity(data, delta.mean(0), self.families)
                for row in sensitive["most_influential"]:
                    keep = self.families != row["beatmapset_id"]
                    ok = keep[data.ia] & keep[data.ib]
                    self.assertAlmostEqual(row["without"], np.average(delta.mean(0)[ok], weights=data.weight[ok]))

    def test_failed_consistency_checks(self):
        path = self.root / "p2/0/od_head/result.json"
        original = json.loads(path.read_text())
        for field in ("power", "arm", "target", "scale", "seed", "scaler", "od_sha256",
                      "val_scores_sha256", "checkpoint_sha256", *report.PAIRED):
            path.write_text(json.dumps(dict(original, **{field: "unexpected"})))
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.read_results(self.root, [0], self.datasets, self.od)
        for name in self.datasets:
            path.write_text(json.dumps({**original, name: {**original[name], "nll": 123.}}))
            with self.subTest(readout=name), self.assertRaisesRegex(ValueError, "failed to reproduce"):
                report.read_results(self.root, [0], self.datasets, self.od)
        with self.assertRaises(ValueError):
            report.summarize(self.root, self.od, self.features, [0, 0])


if __name__ == "__main__":
    unittest.main()
