"""Checks for the record-weighted SV35 length comparison."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from dcr.cnn_history_eval import EvalSet
from scripts import cnn_sv35_length as study


class TestSV35Length(unittest.TestCase):
    def setUp(self):
        # Two periods of one account and one period of another, of unequal sizes.
        rows = pd.DataFrame(
            dict(
                player_id=[1] * 6 + [2] * 3 + [3] * 2,
                player_id_base=[1] * 9 + [2] * 2,
                beatmap_id=[0, 1, 2, 3, 4, 5, 0, 2, 4, 1, 2],
                loss=np.log([0.02, 0.04, 0.03, 0.06, 0.05, 0.08, 0.09, 0.07, 0.02, 0.02, 0.03]),
            )
        )
        self.val = EvalSet(rows.assign(split="val"), "val")
        self.test = EvalSet(rows.assign(split="test", loss=-rows.loss), "test")
        self.frames = [6000, 12000, 12001, 24000, 24001, 42000]
        self.family = np.array([12, 12, 13, 14, 15, 16])
        self.data = {
            "val": {
                "M_0": dict(enumerate([0.0, 1.0, 2.0, 4.0, 3.0, 6.0])),
                "M_1": dict(enumerate([1.0, 2.0, 1.0, 2.0, 3.0, 7.0])),
            },
            "test": {
                "M_0": dict(enumerate([5.0, 3.0, 1.0, 2.0, 4.0, 3.0])),
                "M_1": dict(enumerate([1.0, 3.0, 5.0, 2.0, 1.0, 1.0])),
                "DCR": dict(enumerate([3.0, 5.0, 3.0, 2.0, 1.0, 1.0])),
                "Sunny": dict(enumerate([3.0, 2.0, 3.0, 2.0, 1.0, 2.0])),
            },
        }
        self.scales = {"DCR": 0.6, "Sunny": 1.2}

    def test_duration_boundaries_unordered(self):
        ds = self.test
        bins = study.duration_masks(ds, self.frames)
        np.testing.assert_array_equal(np.sum([bins[k] for k in study.CELLS], axis=0), 1)
        self.assertEqual([bins[k].sum() for k in study.CELLS], [1, 6, 5, 1, 5, 1])
        ds.ia, ds.ib = ds.ib, ds.ia
        reverse = study.duration_masks(ds, self.frames)
        for k in bins:
            np.testing.assert_array_equal(bins[k], reverse[k])

    def test_validation_slopes_seed_nll_and_group_weight(self):
        ds = self.test
        losses, cal = study.calibrated_losses(self.val, ds, self.data, self.scales, ("M",), (0, 1))
        result = study.summarize(ds, self.frames, self.family, losses, ("M",), (0, 1), 0)
        expected = []
        for k, scores in self.data["val"].items():
            beta = self.val.evaluate(scores)["beta"]
            self.assertEqual(cal[k]["beta"], beta)
            expected.append(ds.evaluate(self.data["test"][k], beta=beta)["nll"])
        self.assertAlmostEqual(result["all"]["nll"]["M"], np.mean(expected))
        self.assertAlmostEqual(result["SM"]["weight"], 4 * 0.4 + 1 + 2)
        self.assertAlmostEqual(result["SM"]["share"], (4 * 0.4 + 1 + 2) / 11)
        for k, beta in self.scales.items():
            score = ds.evaluate(self.data["test"][k], beta=beta)["nll"]
            self.assertAlmostEqual(result["all"]["nll"][k], score)
            np.testing.assert_allclose(
                result["all"]["seed_gaps"]["M-" + k], np.array(expected) - score
            )
        for key, delta in result["all"]["delta"].items():
            self.assertAlmostEqual(sum(result[k]["contribution"][key] for k in study.CELLS), delta)
        with self.assertRaises(ValueError):
            study.calibrated_losses(ds, self.val, self.data, self.scales, ("M",), (0, 1))

    def test_paired_bootstrap_clusters_base_accounts(self):
        ds = self.test
        a = np.arange(len(ds.y), dtype=float)
        b = a[::-1] / 2
        reps = 307
        ci = study.account_intervals(ds.account, ds.weight, {"a": a, "b": b}, [("a", "b")], reps)
        indices = [np.flatnonzero(ds.account == i) for i in range(2)]
        samples = []
        for i, j in np.random.default_rng(study.RNG_SEED).integers(2, size=(reps, 2)):
            idx = np.concatenate((indices[i], indices[j]))
            samples.append(np.average((a - b)[idx], weights=ds.weight[idx]))
        np.testing.assert_allclose(ci["a-b"], np.quantile(samples, [0.025, 0.975]))

    def test_leave_family_does_not_double_count(self):
        ds = self.test
        u, v = self.family[ds.ia], self.family[ds.ib]
        a = np.arange(len(ds.y), dtype=float)
        b = a[::-1] / 2
        result = study.leave_family(u, v, ds.weight, {"a": a, "b": b}, [("a", "b")])["a-b"]
        deltas = {}
        for family in np.unique(self.family):
            keep = (u != family) & (v != family)
            deltas[family] = np.average((a - b)[keep], weights=ds.weight[keep])
        self.assertAlmostEqual(result["min"], min(deltas.values()))
        self.assertAlmostEqual(result["max"], max(deltas.values()))

    def test_wrong_ablation_and_mismatched_test_export_rejected(self):
        plan = study.p4.manifest()["plans"]["0"]
        result = dict(
            seed=0,
            arm="R60",
            stage="joint",
            protocol=study.p4.PROTOCOL,
            protocol_sha256=hashlib.sha256(study.p4.SPLIT_INFO.read_bytes()).hexdigest(),
            schedule_sha256=plan["sha256"],
            steps=plan["end"][0],
            views=plan["end"][1],
            sv=False,
            od_input="head",
            power=2,
            scale=0.4,
            primary="full",
            active_cnn_channels=12,
            active_raw_channels=18,
            checkpoint_sha256="a",
        )
        export = dict(seed=0, arm="R60", checkpoint_sha256="a")
        study.check_endpoint("R60", 0, result, export)
        for field, value in (("sv", True), ("active_raw_channels", 20), ("views", 100033)):
            with self.assertRaisesRegex(ValueError, field):
                study.check_endpoint("R60", 0, {**result, field: value}, export)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            study.check_endpoint("R60", 0, result, dict(export, checkpoint_sha256="b"))

    def test_missing_or_duplicate_chart_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "reference"
            folder.mkdir()
            for ids in ([0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5, 5]):
                frame = pd.DataFrame(dict(beatmap_id=ids, split="test", DCR=1.0, Sunny=2.0))
                scores = folder / "scores.csv"
                frame.to_csv(scores, index=False)
                meta = dict(
                    protocol=study.p4.PROTOCOL,
                    audit={
                        "outputs": {"scores.csv": hashlib.sha256(scores.read_bytes()).hexdigest()}
                    },
                )
                (folder / "summary.json").write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, "coverage mismatch|duplicate"):
                    study.load_scores(root, (), (), self.val, self.test, {})


if __name__ == "__main__":
    unittest.main()
