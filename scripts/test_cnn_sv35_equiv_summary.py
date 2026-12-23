"""Synthetic data only. Partial reporting, matched seeds, provenance and folds."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import cnn_sv35_equiv_summary as report


class EquivSummaryTest(unittest.TestCase):
    def test_partial_delta_is_paired_and_ensemble_separate(self):
        ia, ib = np.triu_indices(15, 1)
        ds = SimpleNamespace(split="val", ia=ia, ib=ib, y=(ia + ib) % 2,
                             account=ia, weight=1. + ib % 3)
        family = np.arange(15)
        folds = list(report.make_folds(ds, family, "family"))
        raw = np.random.default_rng(7).normal(size=(3, 15))
        # Same individual scores up to a common shift, but only for seed 1.
        values = {"M": dict(enumerate(raw)), "MC": {1: raw[1] + 8.}}
        masks = {cell: np.arange(len(ia)) % 6 == i for i, cell in enumerate(report.study.CELLS)}
        result = report.analyze(ds, family, folds, values, masks)
        cells = list(result["duration"].values())
        self.assertEqual(sum(row["pairs"] for row in cells), len(ia))
        self.assertNotIn("MC", cells[0]["complete_models"])
        self.assertAlmostEqual(sum(row["share"] * row["complete_models"]["M"] for row in cells),
                               result["models"]["M"]["oof"])
        self.assertAlmostEqual(sum(row["share"] * row["paired"]["MC-M"] for row in cells), 0.)
        self.assertEqual(set(result["paired"]["MC-M"]["by_seed"]), {1})
        self.assertAlmostEqual(result["paired"]["MC-M"]["delta"], 0.)
        self.assertNotIn("oof_mean", result["models"]["MC"])
        self.assertNotIn("oof_mean_delta", result["paired"]["MC-M"])
        self.assertLessEqual(result["models"]["M"]["oof_mean"], result["models"]["M"]["oof"])
        with self.assertRaises(AssertionError):
            report.analyze(ds, family, folds + folds, values)

    def test_augmented_contrasts_only_use_available_seed_pairs(self):
        ia, ib = np.triu_indices(15, 1)
        ds = SimpleNamespace(split="val", ia=ia, ib=ib, y=(ia + ib) % 2,
                             account=ia, weight=1. + ib % 3)
        family = np.arange(15)
        folds = list(report.make_folds(ds, family, "family"))
        raw = np.random.default_rng(3).normal(size=(3, 15))
        scores = {code: dict(enumerate(raw)) for code in ("M", "H60", "MC", "HC")}
        scores["MA"] = {0: raw[0], 2: raw[2]}
        scores["HA"] = {0: raw[0], 1: raw[1]}
        masks = {cell: np.arange(len(ia)) % 6 == i for i, cell in enumerate(report.study.CELLS)}
        results = report.analyze(ds, family, folds, scores, masks)
        paired = results["paired"]
        for group in ("LL", "other"):
            check = results["long_diagnostic"][group]
            self.assertEqual(set(check), {"MA-M_0", "MA-M_2", "HA-H60_0", "HA-H60_1"})
            self.assertAlmostEqual(check["HA-H60_0"]["leave_family"]["max"], 0.)
        for contrast, seeds in (("MA-M", {0, 2}), ("MA-MC", {0, 2}),
                                ("HA-H60", {0, 1}), ("HA-HC", {0, 1}), ("HA-MA", {0})):
            self.assertEqual(set(paired[contrast]["by_seed"]), seeds)
            self.assertAlmostEqual(paired[contrast]["delta"], 0.)

    def test_train_log_completion(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "MT/1"
            (path / "warm").mkdir(parents=True)
            (path / "joint").mkdir()
            warm_steps = report.p4.manifest()["plans"]["1"]["warm"][0]
            (path / "train.log").write_text(f"Step 250 {warm_steps} 0 0 0\n")
            self.assertEqual(report.progress(root)["MT"][1], f"warm 250/{warm_steps}")
            (path / "warm/result.json").write_text("{}")
            self.assertEqual(report.progress(root)["MT"][1], "warm done")
            (path / "train.log").write_text("Step 500 3547 0 0 0\n")
            self.assertEqual(report.progress(root)["MT"][1], "joint 500/3547")
            (path / "joint/result.json").write_text("{}")
            self.assertEqual(report.progress(root)["MT"][1], "published")

    def test_endpoint_rejects_stale_scores_and_wrong_schedule(self):
        self.check_endpoint("HC", "S", 251746, "H60", 289138)

    def test_augmented_endpoints(self):
        self.check_endpoint("MA", "M", 503490, "M", 503490)
        self.check_endpoint("HA", "S", 503490, "H60", 578274)

    def check_endpoint(self, code, first_arm, first_params, last_arm, last_params):
        plan = report.p4.manifest()["plans"]["0"]
        cut, warm_views = plan["warm"]
        steps, views = plan["end"]
        shared = dict(code=code, seed=0, protocol=report.p4.PROTOCOL, end_lr=.1, c2=True, relative=False,
                      objective="bt", sv=False, od_input="head", scale=.4, power=2,
                      precision="bf16", schedule=plan["sha256"])
        if code in ("MA", "HA"):
            shared.update(c2=False, jitter=True, random_mirror=True, mirror_prob=.5,
                          phase_ms=20, soft=False, soft_pool=False, views_per_chart=1)
        cv = SimpleNamespace(
            val=SimpleNamespace(ids=[7], evaluate=lambda *_a, **_kw: {"nll": .5}),
            read_scores=lambda _: np.array([1.]),
        )
        with (TemporaryDirectory() as tmp, patch.object(report.study, "ROOT", Path(tmp)),
              patch.object(report, "stage_plans", return_value={"warm": "a", "joint": "b"})):
            root = Path(tmp)
            stats = root / "stats.json"
            stats.write_text("{}")
            shared.update(stats=report._sha(stats))
            warm, joint = root / code / "0/warm", root / code / "0/joint"
            warm.mkdir(parents=True)
            joint.mkdir()
            (warm / "final.pt").write_bytes(b"warm")
            warm_hash = report._sha(warm / "final.pt")
            (warm / "result.json").write_text(json.dumps(dict(
                config=dict(shared, stage="warm", arm=first_arm, parameters=first_params,
                            offset=0, steps=cut, views=warm_views, plan="a"),
                files={"final.pt": warm_hash})))
            cfg = dict(shared, stage="joint", arm=last_arm, parameters=last_params, offset=cut, steps=steps-cut,
                       views=views-warm_views, plan="b", warm=warm_hash)
            model = {"od_slope": torch.zeros(())}
            torch.save(dict(config=cfg, model=model), joint / "final.pt")
            state = hashlib.sha256(b"od_slope" + model["od_slope"].numpy().tobytes()).hexdigest()
            (joint / "val_scores.csv").write_text("stub")
            row = dict(config=cfg, state=state, od_slope=0.,
                       files={f: report._sha(joint / f) for f in ("final.pt", "val_scores.csv")},
                       val=dict(nll=.5), unscaled=dict(nll=.5))
            (joint / "result.json").write_text(json.dumps(row))
            np.testing.assert_array_equal(report.endpoint(cv, root, code, 0), [1.])
            if code in ("MA", "HA"):
                for field in ("jitter", "random_mirror", "relative", "c2", "parameters",
                              "phase_ms", "mirror_prob", "views_per_chart", "soft", "soft_pool"):
                    corrupted = dict(cfg, **{field: not cfg[field]})
                    (joint / "result.json").write_text(json.dumps(dict(row, config=corrupted)))
                    with self.assertRaisesRegex(ValueError, field):
                        report.endpoint(cv, root, code, 0)
                (joint / "result.json").write_text(json.dumps(row))
            (joint / "val_scores.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                report.endpoint(cv, root, code, 0)
            cfg["plan"] = "a"
            (joint / "result.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "plan"):
                report.endpoint(cv, root, code, 0)
