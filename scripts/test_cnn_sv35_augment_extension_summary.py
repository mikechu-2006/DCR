"""Synthetic continuation audit, paired effects and uncertainty."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import cnn_sv35_augment_extension_summary as report


def synthetic():
    ia, ib = np.triu_indices(15, 1)
    ds = SimpleNamespace(split="val", ia=ia, ib=ib, y=(ia + ib) % 2,
                         account=ia, weight=1. + ib % 3, ids=list(range(15)))
    family = np.arange(15)
    masks = {cell: np.arange(len(ia)) % 6 == i for i, cell in enumerate(report.study.CELLS)}
    masks["all"] = np.ones(len(ia), bool)
    cv = object.__new__(report.audit.CalibrationCV)
    cv.val, cv.family, cv.fold_seed, cv.masks = ds, family, 71, masks
    cv.folds = {"family": list(report.audit.make_folds(ds, family, "family", cv.fold_seed))}
    ds.losses = lambda x, beta: np.logaddexp(0, (x[ib]-x[ia])*beta*(1-2*ds.y))
    rng = np.random.default_rng(27)
    raw = {k: dict(enumerate(rng.normal(size=(3, 15)))) for k in ("HA@30", "H60@30", "HA@50", "H60@50")}
    return cv, raw


class ExtensionSummaryTest(unittest.TestCase):
    def test_budget_only_uses_complete_endpoints_and_paired_seeds(self):
        def row(vals, pooled, complete=True):
            return dict(single=dict(nll=float(np.mean(vals)), by_seed=dict(enumerate(vals))),
                        raw_mean=dict(nll=pooled), complete=complete)
        series = {"HA@30": row([.506]*3, .500), "HA@50": row([.505]*3, .499),
                  "HA@68": row([.498]*3, .495), "HA@70": row([.501], .498, False)}
        self.assertIsNone(report.budget(series)["continue_to_90"])
        for values, ensemble, expected in [
            ([.504, .504, .505], .4995, True),
            ([.501, .505, .506], .498, False),
            ([.504, .504, .505], .4996, False),
            ([.5048]*3, .498, False),
        ]:
            series["HA@70"] = row(values, ensemble)
            result = report.budget(series)
            self.assertEqual(result["reference"], 50)
            self.assertIs(result["continue_to_90"], expected)

    def test_matched_did_and_ensembles(self):
        cv, raw = synthetic()
        result = report.analyze(cv, raw)
        models = result["models"]
        did = result["paired"]["DID@50"]
        self.assertTrue(did["complete"])
        for mode in report.MODES:
            diff = models["HA@50"][mode]["nll"] - models["HA@30"][mode]["nll"]
            diff -= models["H60@50"][mode]["nll"] - models["H60@30"][mode]["nll"]
            self.assertAlmostEqual(did[mode]["delta"], diff)
            self.assertAlmostEqual(sum(v["share"] * did[mode]["duration"][k]
                                       for k, v in result["duration"].items()), diff)
            self.assertEqual(len(did[mode]["account95"]), 2)
            self.assertLessEqual(did[mode]["leave_family"]["min"], did[mode]["leave_family"]["max"])
        row = models["HA@50"]
        self.assertAlmostEqual(row["single"]["nll"], np.mean(list(row["single"]["by_seed"].values())))
        self.assertLess(row["logit_mean"]["nll"], row["single"]["nll"])
        scores = np.mean(list(raw["HA@50"].values()), axis=0)
        loss = cv.crossfit(scores, include_length=False)["global_loss"]
        self.assertAlmostEqual(row["raw_mean"]["nll"], np.average(loss, weights=cv.val.weight))
        self.assertNotAlmostEqual(row["logit_mean"]["nll"], row["raw_mean"]["nll"])

    def test_partial_points_use_common_seed_only(self):
        cv, raw = synthetic()
        raw["HA@50"] = {1: raw["HA@30"][1] + 5.}
        raw["HA@52"] = {0: raw["HA@30"][0]}
        result = report.analyze(cv, raw)
        delta = result["paired"]["HA@50-HA@30"]
        self.assertEqual(delta["seeds"], [1])
        self.assertFalse(delta["complete"])
        self.assertNotIn("raw_mean", result["models"]["HA@50"])
        self.assertNotIn("logit_mean", delta)
        self.assertAlmostEqual(delta["single"]["delta"], 0.)
        self.assertNotIn("HA@52-HA@50", result["paired"])
        self.assertEqual(result["paired"]["DID@50"]["seeds"], [1])
        self.assertAlmostEqual(result["paired"]["DID@50"]["single"]["delta"],
                               -result["paired"]["H60@50-H60@30"]["single"]["by_seed"][1])

    def test_quarter_steps_align(self):
        for n in (3554, 3547, 3544):
            for target in report.STAGES:
                schedule = report.milestones(n, target)
                self.assertEqual(len(schedule), 11)
                for step, add in report.quarters(n).items():
                    self.assertEqual(schedule[step], target-20+add)

    def test_snapshot_weight_and_cumulative_probe_checks(self):
        cfg = dict(stage="extension", offset=43, steps=12, intermediate=[6])
        sample = dict(pairs=40, charts=12)
        model = {"od_slope": torch.zeros(()), "local.conv1.weight": torch.zeros(1, 15, 1)}
        info = dict(state=report.digest_state(model), od_slope=0.,
                    train_probe=dict(step=49, views=129, loss=.52, **sample))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            point = path / "step6"
            point.mkdir()
            for file in ("val_scores.csv", "train_scores.csv", "step6/metrics.json", "step6/val_scores.csv"):
                (path / file).write_bytes(b"data")
            torch.save(dict(model=model, config=cfg, step=6), point / "snapshot.pt")
            torch.save(dict(model=model, config=cfg), path / "final.pt")
            files = {str(f.relative_to(path)): report.sha(f) for f in path.rglob("*") if f.is_file()}
            row = dict(info, config=cfg, files=files)
            report.verify_endpoint(path, row)
            self.assertEqual(report.verify_probe(point, info, cfg, 6, 129, sample), info["train_probe"])
            with self.assertRaisesRegex(ValueError, "views"):
                report.verify_probe(point, info, cfg, 6, 130, sample)
            with self.assertRaisesRegex(ValueError, "Invalid model"):
                report.verify_probe(point, dict(info, state="x"*64), cfg, 6, 129, sample)
            torch.save(dict(model=model, config=cfg, step=5), point / "snapshot.pt")
            with self.assertRaisesRegex(ValueError, "step"):
                report.verify_probe(point, info, cfg, 6, 129, sample)
            with self.assertRaisesRegex(ValueError, "manifest"):
                report.verify_endpoint(path, row)
            with patch.object(report, "sha", side_effect=AssertionError("Unexpected disk access")):
                with self.assertRaisesRegex(ValueError, "manifest"):
                    report.verify_endpoint(path, dict(row, files=dict(files, unrelated="x")))


if __name__ == "__main__":
    unittest.main()
