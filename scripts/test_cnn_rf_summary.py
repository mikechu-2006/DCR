"""Synthetic paired RF endpoints, calibration, split hygiene and warm-start checks."""
from __future__ import annotations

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
from scripts import cnn_rf_summary as report  # noqa: E402


class RFSummaryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archived = self.root / "archived"
        self.od = self.root / "od.csv"
        self.features = self.root / "val.csv"
        self.features.write_text("mock")
        for name in ("SPLIT", "MANIFEST"):
            self.mock(report.base.data, name, self.root / name)
        report.base.data.SPLIT.write_text("p4")
        records = [("val", seg, account, chart, np.log(.05 if chart in failures else .02))
                   for seg, account, failures in [(1, 1, (2, 4, 6)), (2, 1, (3, 5)), (3, 2, (4, 5)), (4, 3, (5,))]
                   for chart in range(1, 7)]
        self.val = EvalSet(pd.DataFrame(records, columns=[
            "split", "player_id", "player_id_base", "beatmap_id", "loss"]), "val")
        self.data = dict(dan=report.target_set(self.val), validation=self.val)
        od = pd.DataFrame(dict(beatmap_id=self.val.ids, checksum=list("abcdef"),
                               od=[7, 7, 8, 9, 9, 9], split="val"))
        od.to_csv(self.od, index=False)
        od[["beatmap_id", "checksum"]].to_csv(report.base.data.MANIFEST, index=False)
        self.mock(report.old, "OD_DIGEST", report.base.digest(self.od))
        self.mock(report.base, "development_rows", lambda: self.val.rows)
        self.mock(report.base, "validation_set", lambda rows: self.val)
        self.mock(report.base, "validation_features", lambda v, n, f: (
            np.array([6, 7, 8, 10, 12, 13]), np.array([1, 1, 2, 3, 4, 4])))
        self.rng = np.random.default_rng(32)

    def mock(self, obj, name, value):
        m = patch.object(obj, name, value)
        m.start()
        self.addCleanup(m.stop)

    def write(self, seed, arm, stage):
        directory = self.root / str(seed) / arm
        if arm == "no_tempo":
            directory = self.archived / "p2" / str(seed) / arm
        elif stage == "warm":
            directory /= "warm"
        directory.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(dict(beatmap_id=self.val.ids, n_frames=[9000, 11000, 13000, 14000, 15000, 16000],
                                  score=self.rng.normal(size=6))).set_index("beatmap_id")
        frame.iloc[::-1].to_csv(directory / "val_scores.csv")
        (directory / "final.pt").write_text(str(directory))
        steps, views = report.base.data.SCHEDULES[seed][int(stage == "joint")]
        row = dict(seed=seed, arm=arm, scale=.4, target=.965, precision="bf16", steps=steps, views=views,
                   objective="bt", power=2, budget=100000 if stage == "warm" else 300000,
                   scaler={"charts": 10993}, stats_sha256="stats", sources={"training": "trainer"},
                   split_sha256=report.base.digest(report.base.data.SPLIT), cache_sha256="cache",
                   od_sha256=report.old.OD_DIGEST, init_sha256=f"cnn_{seed}", max_frames=report.old.MAX_FRAMES,
                   val_scores_sha256=report.base.digest(directory / "val_scores.csv"),
                   checkpoint_sha256=report.base.digest(directory / "final.pt"),
                   train_sha256="trainer", model_sha256="cnn")
        if arm == "no_tempo":
            row.update(power=2, objective="bt", budget=100000, od_slope=0.,
                       schedule_sha256=report.PREFIX_DIGESTS[seed], init_sha256="old")
        else:
            start, count = report.base.data.SCHEDULES[seed][0] if stage == "joint" else (0, 0)
            probes = [dict(step=start, views=count, loss=.62)]
            probes.extend(dict(step=start+800*i, views=count+50000*i, loss=.62)
                          for i in range(1, 4 if stage == "joint" else 2))
            probes.append(dict(step=steps, views=views, loss=.62))
            row.update(stage=stage, schedule_sha256=report.base.data.PLAN_DIGESTS[seed],
                       probes=probes, field=report.FIELDS[arm], channels=15,
                       raw_channels=20 if arm.startswith("R") else 0,
                       parameters=578273 if arm in report.HYBRIDS else 503489)
            if stage == "joint":
                parent = arm if arm in report.PURE else "S"
                row["warm_sha256"] = report.base.digest(self.root / str(seed) / parent / "warm" / "final.pt")
            if arm in report.HYBRIDS:
                row.update(attention_sha256="attn", attn_init_sha256=f"block_{seed}")
        for name, dataset in self.data.items():
            row[name] = dataset.evaluate(frame.score.to_dict())
        (directory / "result.json").write_text(json.dumps(row))

    def test_baseline_only(self):
        for seed in (0, 1):
            for arm in report.BASELINE:
                self.write(seed, arm, "warm")
        out = report.summarize(self.root, self.od, self.features, [0, 1], self.archived)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["primary_contrasts"], ["S-no_tempo"])
        self.assertEqual(out["stage"], "warm")
        self.assertEqual(out["training_probe"]["warm"]["mean_loss"]["S"], [.62]*3)
        self.assertLess(len(self.data["dan"].y), len(self.val.y))
        for name, readout in out["readouts"].items():
            by_seed = readout["by_seed"]
            groups = readout["groups"]
            self.assertEqual(groups["overall"]["pairs"], len(self.data[name].y))
            self.assertAlmostEqual(groups["same_od"]["share"] + groups["different_od"]["share"], 1)
            diff = [a["nll"] - b["nll"] for a, b in zip(by_seed["S"], by_seed["no_tempo"], strict=True)]
            np.testing.assert_allclose(groups["overall"]["contrasts"]["S-no_tempo"]["by_seed"], diff, atol=1e-12)
        with (self.archived / "p2" / "0" / "no_tempo" / "val_scores.csv").open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "val_scores_sha256"):
            report.summarize(self.root, self.od, self.features, [0, 1], self.archived)

    def test_all_arms(self):
        for seed in report.base.SEEDS:
            for arm in report.PURE:
                self.write(seed, arm, "warm")
            for arm in report.PURE + report.HYBRIDS:
                self.write(seed, arm, "joint")
        out = report.summarize(self.root, self.od, self.features)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["primary_contrasts"], ["L-S", "R60-H60"])
        self.assertEqual(out["runs"][0]["curves"]["R60"]["warm"], out["runs"][0]["curves"]["S"]["warm"])
        self.assertIn("R60_beats_S", out["practical_checks"])
        self.assertEqual(out["training_probe"]["joint"]["mean_delta"][report.INTERACTION], [0.]*5)
        for readout in out["readouts"].values():
            c = readout["groups"]["overall"]["contrasts"]
            self.assertEqual(len(c), len(report.PAIRS) + 1)
            self.assertEqual(set(readout["leave_one_mapset_out"]), set(c))
            np.testing.assert_allclose(c[report.INTERACTION]["by_seed"],
                                       np.subtract(c["R60-H60"]["by_seed"], c["R16-H16"]["by_seed"]), atol=1e-12)
            for a, b in report.PAIRS:
                self.assertAlmostEqual(c[f"{a}-{b}"]["mean"], readout["means"][a]["nll"]-readout["means"][b]["nll"])
        path = self.root / "0" / "R60" / "result.json"
        row = json.loads(path.read_text())
        for field in ("warm_sha256", "attn_init_sha256", "init_sha256", "schedule_sha256", "target",
                      "raw_channels", "stats_sha256", "power", "field"):
            path.write_text(json.dumps({**row, field: "wrong"}))
            with self.assertRaises(ValueError, msg=field):
                report.read_results(self.root, [0], self.data, self.od)

    def test_partial_array_requires_explicit_matched_subset(self):
        for seed in report.base.SEEDS:
            for arm in report.PURE:
                self.write(seed, arm, "warm")
                self.write(seed, arm, "joint")
        self.write(0, "H16", "joint")
        with self.assertRaises(FileNotFoundError):
            report.summarize(self.root, self.od, self.features)
        with self.assertRaises(FileNotFoundError):
            report.summarize(self.root, self.od, self.features, hybrids=("H16",))
        pure = report.summarize(self.root, self.od, self.features, hybrids=())
        self.assertEqual(pure["arms"], list(report.PURE))
        self.assertEqual(pure["omitted_hybrids"], list(report.HYBRIDS))
        self.assertEqual(list(pure["practical_checks"]), ["L-S"])
        self.assertEqual(len(pure["readouts"]["dan"]["groups"]["overall"]["contrasts"]), 6)
        single = report.summarize(self.root, self.od, self.features, [0], hybrids=("H16",))
        self.assertEqual(single["practical_checks"], {})
        self.assertEqual(single["seeds"], [0])
        contrasts = single["readouts"]["dan"]["groups"]["overall"]["contrasts"]
        self.assertEqual(len(contrasts["H16-M"]["by_seed"]), 1)
        self.assertNotIn(report.INTERACTION, contrasts)
        self.assertNotIn("R60-H60", contrasts)

    def test_transferred_warm_start_requires_equal_probe_scores(self):
        for arm in report.PURE:
            self.write(0, arm, "warm")
            self.write(0, arm, "joint")
        self.write(0, "H60", "joint")
        folder = self.root / "resume_logs"
        folder.mkdir()
        path = self.root / "0/H60/result.json"
        row = json.loads(path.read_text())
        before = row["probes"][0]
        after = dict(before, loss=before["loss"] + 1.7e-6)
        record = dict(source=before, local=after, checkpoint=row["warm_sha256"],
                      attention=row["attn_init_sha256"], score_sha256="scores",
                      drift=after["loss"] - before["loss"])
        for gpu in range(2):
            replay = dict(gpu=gpu, uuid=str(gpu), name="simulated", starts={"0": record})
            (folder / f"preflight_{gpu}.json").write_text(json.dumps(replay))
        row["transfer"] = dict(record, runtime={"name": "simulated"},
                               adapter_sha256=report.base.digest(Path(__file__).with_name("cnn_rf_transfer.py")))
        row["warm_loss"] = after["loss"]
        row["probes"][0] = dict(after, score_sha256="scores")
        path.write_text(json.dumps(row))
        report.read_results(self.root, [0], self.data, self.od, hybrids=("H60",))
        row["probes"][0]["score_sha256"] = "changed"
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "destination replay"):
            report.read_results(self.root, [0], self.data, self.od, hybrids=("H60",))
        row["probes"][0]["score_sha256"] = "scores"
        path.write_text(json.dumps(row))
        replay["uuid"] = "0"
        (folder / "preflight_1.json").write_text(json.dumps(replay))
        with self.assertRaisesRegex(ValueError, "Duplicate device"):
            report.read_results(self.root, [0], self.data, self.od, hybrids=("H60",))

    def test_interaction_cancels_paired_noise(self):
        noise = self.rng.normal(size=(3, len(self.val.y)))
        losses = {a: 1.1 + noise for a in report.PURE + report.HYBRIDS}
        losses.update(R16=noise + .7, R60=noise + .8)
        row = report.group_report(self.val, losses, np.ones_like(self.val.y, dtype=bool))
        np.testing.assert_allclose(row["contrasts"][report.INTERACTION]["ci_95"], [.1, .1])


if __name__ == "__main__":
    unittest.main()
