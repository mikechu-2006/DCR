"""Synthetic H60 continuations with distinct OD routes and same-device replay."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_h60_od_summary as report, test_cnn_rf_summary as fixtures  # noqa: E402


class H60ODSummaryTest(unittest.TestCase):
    def setUp(self):
        self.fx = fixtures.RFSummaryTest()
        self.addCleanup(self.fx.doCleanups)
        self.fx.setUp()
        self.root = self.fx.root
        self.starts = {}
        self.write_seed(0)
        self.head = self.root / "h60_od/0/head"
        self.zero = self.root / "h60_od/0/zero"

    def save(self, path, cfg, probes, scores, slope=None):
        path.mkdir(parents=True, exist_ok=True)
        state = {"local.conv1.weight": torch.zeros(2, 15, 1)}
        if slope is not None:
            state["od_slope"] = torch.tensor(slope)
        if "od_input" not in cfg:
            state["local.conv1.weight"][:, 14] = 1.
        torch.save(dict(model=state, config=cfg), path / "final.pt")
        (path / "config.json").write_text(json.dumps(cfg))
        scores.to_csv(path / "val_scores.csv")
        row = dict(cfg, probes=probes, checkpoint_sha256=report.base.digest(path / "final.pt"),
                   val_scores_sha256=report.base.digest(path / "val_scores.csv"))
        for name, ds in self.fx.data.items():
            row[name] = ds.evaluate(scores.score.to_dict())
        if cfg["stage"] == "warm" and slope is not None:
            row["od_slope"] = slope
        (path / "result.json").write_text(json.dumps(row))
        return row

    def write_seed(self, seed):
        path = self.root / str(seed)
        cfg, probes = {}, {}
        for stage, arm, name in (("warm", "S", "S/warm"), ("joint", "H60", "H60")):
            self.fx.write(seed, arm, stage)
            row = json.loads((path / name / "result.json").read_text())
            cfg[stage] = {k: v for k, v in row.items() if k not in
                          ("probes", "checkpoint_sha256", "val_scores_sha256", "dan", "validation")}
            probes[stage] = [dict(p, pairs=20, charts=6) for p in row["probes"]]
        scores = pd.read_csv(path / "H60/val_scores.csv").set_index("beatmap_id")
        s = self.save(path / "S/warm", cfg["warm"], probes["warm"], scores)
        before = probes["warm"][-1]
        local = dict(before, loss=.620003)
        record = dict(source=before, local=local, checkpoint=s["checkpoint_sha256"],
                      attention=cfg["joint"]["attn_init_sha256"], score_sha256="input",
                      drift=local["loss"] - before["loss"])
        self.starts[str(seed)] = record
        logs = self.root / "resume_logs"
        logs.mkdir(exist_ok=True)
        for gpu in range(2):
            replay = dict(gpu=gpu, uuid=str(gpu), name="mock", starts=self.starts)
            (logs / f"preflight_{gpu}.json").write_text(json.dumps(replay))
        adapter = report.base.digest(Path(__file__).with_name("cnn_rf_transfer.py"))
        transfer = dict(record, runtime={"name": "mock"}, adapter_sha256=adapter)
        input_cfg = dict(cfg["joint"], warm_sha256=s["checkpoint_sha256"], warm_loss=local["loss"],
                         transfer=transfer)
        self.save(path / "H60", input_cfg, [dict(local, score_sha256="input"), *probes["joint"][1:]], scores)
        for a, tag in (("head", "head"), ("zero", "control")):
            head = a == "head"
            digest = report.base.digest(Path(__file__).with_name(f"cnn_rf_od_{tag}.py"))
            warm_cfg = dict(cfg["warm"], od_input=a, parameters=503489 + int(head))
            warm_cfg[f"{tag}_sha256"] = digest
            source = dict(before, loss=.61 if head else .63)
            warm = self.save(self.root / f"od_{tag}" / str(seed), warm_cfg, [*probes["warm"][:-1], source],
                             scores, .125 if head else None)
            first = dict(source, loss=source["loss"] + .000002, score_sha256=a)
            new_cfg = dict(cfg["joint"], od_input=a, parameters=578273 + int(head), warm_loss=first["loss"],
                           warm_sha256=warm["checkpoint_sha256"], warm_source_probe=source,
                           warm_od_slope=.125 if head else 0., warm_code_sha256=digest, warm_score_sha256=a,
                           runtime={"name": "mock"}, adapter_sha256=adapter,
                           route_sha256=report.base.digest(report.routed.__file__))
            self.save(self.root / "h60_od" / str(seed) / a, new_cfg, [first, *probes["joint"][1:]],
                      scores.assign(score=self.fx.rng.normal(size=len(scores))), .25 if head else None)

    def summary(self, seeds=(0,)):
        return report.summarize(self.root, self.fx.od, self.fx.features, seeds)

    def test_three_seed_contrasts(self):
        for i in (1, 2):
            self.write_seed(i)
        out = report.summarize(self.root, self.fx.od, self.fx.features)
        json.dumps(out, allow_nan=False)
        self.assertTrue(out["complete"])
        self.assertEqual(out["od_slope"][1], {"warm": .125, "joint": .25})
        self.assertAlmostEqual(out["training_probe"]["joint"]["mean_delta"]["head-zero"][0], -.02)
        for name, rows in out["readouts"].items():
            group = rows["groups"]["overall"]
            self.assertEqual(group["pairs"], len(self.fx.data[name].y))
            self.assertEqual(set(group["contrasts"]), {"head-zero", "head-input", "zero-input"})
            self.assertEqual(set(rows["leave_one_mapset_out"]), set(group["contrasts"]))
            self.assertAlmostEqual(sum(rows["groups"][k]["share"] for k in ("same_od", "different_od")), 1.)
            for a, b in report.PAIRS:
                v = group["contrasts"][f"{a}-{b}"]
                diff = [x["nll"] - y["nll"] for x, y in zip(rows["by_seed"][a], rows["by_seed"][b], strict=True)]
                np.testing.assert_allclose(v["by_seed"], diff, atol=1e-12)
                self.assertAlmostEqual(v["mean"], group["nll"][a] - group["nll"][b])
                self.assertEqual(len(v["ci_95"]), 2)

    def test_explicit_subset_preserves_full_summary(self):
        with self.assertRaises(FileNotFoundError):
            report.summarize(self.root, self.fx.od, self.fx.features)
        with self.assertRaises(ValueError):
            self.summary((0, 0))
        args = ["summary", "--run-dir", str(self.root), "--od-table", str(self.fx.od),
                "--val-features", str(self.fx.features), "--seeds", "0"]
        with patch.object(sys, "argv", args), patch("builtins.print"):
            report.main()
        out = json.loads((self.root / "h60_od/summary_seeds_0.json").read_text())
        self.assertFalse(out["complete"])
        self.assertEqual(out["seeds"], [0])
        self.assertFalse((self.root / "h60_od/summary.json").exists())

    def test_route_and_probe_mismatch(self):
        path = self.head / "result.json"
        row = json.loads(path.read_text())
        for key in ("od_input", "parameters", "warm_sha256", "warm_loss", "warm_od_slope", "runtime",
                    "attn_init_sha256", "schedule_sha256", "route_sha256", "raw_channels", "val_scores_sha256"):
            path.write_text(json.dumps({**row, key: "wrong"}))
            with self.assertRaises(ValueError, msg=key):
                self.summary()
        for index, key, wrong in ((0, "score_sha256", "wrong"), (2, "step", row["probes"][2]["step"] + 1)):
            curve = row["probes"].copy()
            curve[index] = dict(curve[index], **{key: wrong})
            path.write_text(json.dumps(dict(row, probes=curve)))
            with self.assertRaises(ValueError, msg=key):
                self.summary()
        path.write_text(json.dumps(dict(row, dan=dict(row["dan"], nll=.99))))
        with self.assertRaisesRegex(ValueError, "reproduce"):
            self.summary()

    def test_checkpoint_contents(self):
        for path, change in ((self.head, "plane"), (self.zero, "plane"), (self.zero, "extra"),
                             (self.head, "missing"), (self.head, "nan")):
            pt, result = path / "final.pt", path / "result.json"
            saved, row = pt.read_bytes(), result.read_bytes()
            state = torch.load(pt, map_location="cpu", weights_only=True)
            if change == "plane":
                state["model"]["local.conv1.weight"][:, 14] = 1
            elif change == "missing":
                del state["model"]["od_slope"]
            else:
                state["model"]["od_slope"] = torch.tensor(float("nan") if change == "nan" else 0.)
            torch.save(state, pt)
            result.write_text(json.dumps(dict(json.loads(row), checkpoint_sha256=report.base.digest(pt))))
            with self.assertRaisesRegex(ValueError, "OD", msg=change):
                self.summary()
            pt.write_bytes(saved)
            result.write_bytes(row)


if __name__ == "__main__":
    unittest.main()
