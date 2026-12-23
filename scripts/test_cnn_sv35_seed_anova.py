"""Synthetic seed-factor tests. No checkpoints or predictions are required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from scripts import cnn_sv35_seed_anova as experiment


def config(name):
    bits = name if name in experiment.CELLS else name[-1] * 4
    plan = experiment.p4.manifest()["plans"][bits[3]]
    return dict(
        task=name,
        levels=list(map(int, bits)),
        stage="joint",
        field=6001,
        schedule=plan["sha256"],
        config=dict(protocol=experiment.p4.PROTOCOL, sv=False, od_input="head"),
        steps=plan["end"][0] - plan["warm"][0],
        views=plan["end"][1] - plan["warm"][1],
        warm=bits[:2],
        initial=bits[:3],
        attention=bits[2],
        sha=name if name.startswith("order") else bits[3],
    )


class SeedAnovaTests(unittest.TestCase):
    def setUp(self):
        self.ds = SimpleNamespace(
            ids=[0, 1, 2, 3],
            split="val",
            ia=np.array([0, 0, 0, 1, 1, 2]),
            ib=np.array([1, 2, 3, 2, 3, 3]),
            y=np.array([0.0, 1.0, 1.0, 0.0, 0.5, 1.0]),
            weight=np.array([1.0, 2.0, 3.0, 2.0, 1.0, 2.0]),
            account=np.arange(6),
        )
        rng = np.random.default_rng(3)
        self.values = {name: rng.normal(size=4) for name in experiment.NAMES}
        for i in "01":
            self.values["copy" + i] = self.values[i * 4].copy()

    def test_weighted_orthogonality(self):
        x = []
        for cell in experiment.CELLS:
            a, b, c, d = [2 * int(s) - 1 for s in cell]
            x.append([100 + a, 30 + 3 * b * c, -20 + 2 * a * b * c * d])
        total, parts = experiment.orthogonal(np.array(x), np.array([1.0, 3.0, 6.0]))
        expect = np.zeros(15)
        expect[0], expect[experiment.TERMS.index((1, 2))], expect[-1] = 0.1, 2.7, 2.4
        np.testing.assert_allclose(parts, expect)
        np.testing.assert_allclose(total.sum(axis=0), [1.0, 9.0, 4.0])

    def test_shape_is_invariant_to_offset_and_positive_scale(self):
        raw, shape, _ = experiment.margins(self.ds, self.values)
        scaled = {
            key: i + v * (i + 1) for i, (key, v) in enumerate(self.values.items())
        }
        new_raw, new_shape, _ = experiment.margins(self.ds, scaled)
        self.assertFalse(np.allclose(raw, new_raw))
        np.testing.assert_allclose(shape, new_shape, atol=1e-14)
        np.testing.assert_allclose(
            np.average(shape**2, weights=self.ds.weight, axis=1), 1
        )

    def test_scale_only(self):
        inputs = {
            name: np.arange(4, dtype=float) * (1 + int(name[-1]))
            for name in experiment.NAMES
        }
        result, _ = experiment.analyze(self.ds, inputs)
        self.assertAlmostEqual(result["shape"]["variance"], 0)
        self.assertIsNone(result["shape"]["interactions"])
        self.assertAlmostEqual(result["raw"]["factors"]["joint_plan"]["main"], 1)
        self.assertAlmostEqual(result["contrasts"]["joint_plan"]["disagreement"], 0)
        self.assertGreater(result["contrasts"]["joint_plan"]["jensen"], 0)

    def test_flip_jensen_and_total(self):
        r, t = experiment.analyze(self.ds, self.values, np.arange(4))
        controls = r["contrasts"]
        self.assertEqual(controls["copy"]["jensen"], 0)
        self.assertGreater(controls["order"]["shape_mse"], 0)
        self.assertEqual(len(t["contrasts"]), 37)
        self.assertEqual(len(t["sensitivity"]), 16)
        for row in t["sensitivity"].itertuples():
            self.assertAlmostEqual(
                row.share, r[row.mode]["factors"][row.factor][row.term]
            )
        for mode in ("raw", "shape"):
            factors = r[mode]["factors"]
            self.assertAlmostEqual(
                sum(x["main"] for x in factors.values()) + r[mode]["interactions"], 1
            )
            for f in experiment.FACTORS:
                self.assertEqual(sum(t["contrasts"].kind == f), 8)
                self.assertAlmostEqual(
                    controls[f][mode + "_mse"],
                    4 * factors[f]["total"] * r[mode]["variance"],
                )
        raw, _, _ = experiment.margins(self.ds, self.values)

        def loss(z):
            return np.average(
                np.logaddexp(0, z) - self.ds.y * z, weights=self.ds.weight
            )

        a, b = raw[0], raw[15]
        self.assertAlmostEqual(
            controls["diagonal"]["jensen"], (loss(a) + loss(b)) / 2 - loss((a + b) / 2)
        )
        json.dumps(r, allow_nan=False)

    def test_require_complete_validation(self):
        self.ds.split = "test"
        with self.assertRaises(ValueError):
            experiment.analyze(self.ds, self.values)
        self.ds.split = "val"
        self.values["1111"][:] = 0
        with self.assertRaises(ValueError):
            experiment.analyze(self.ds, self.values)
        del self.values["1111"]
        with self.assertRaises(ValueError):
            experiment.analyze(self.ds, self.values)

    def test_detect_swapped_sources(self):
        configs = {k: config(k) for k in experiment.NAMES}
        experiment.check_design(configs)
        for k in ("warm", "initial", "attention", "sha"):
            changed = dict(configs)
            changed["copy1"] = {**changed["copy1"], k: "wrong"}
            with self.assertRaises(ValueError):
                experiment.check_design(changed)
        configs["order0"]["sha"] = configs["0000"]["sha"]
        with self.assertRaises(ValueError):
            experiment.check_design(configs)

    def test_check_hash(self):
        cv = SimpleNamespace(
            val=self.ds, read_scores=lambda p: pd.read_csv(p).score.to_numpy()
        )
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name, values in self.values.items():
                path = root / name / "val_scores.csv"
                path.parent.mkdir()
                pd.DataFrame(dict(score=values)).to_csv(path, index=False)
                info = {
                    "config": config(name),
                    "files": {path.name: experiment._sha(path)},
                }
                path.with_name("result.json").write_text(json.dumps(info))
            values, _ = experiment.inputs(cv, root)
            self.assertEqual(set(values), set(experiment.NAMES))
            path.write_text("corrupted")
            with self.assertRaisesRegex(ValueError, "digest"):
                experiment.inputs(cv, root)


if __name__ == "__main__":
    unittest.main()
