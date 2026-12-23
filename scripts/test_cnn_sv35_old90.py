"""Offline checks for staged training and validation-only probability calibration."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts import cnn_sv35_old90_eval as ev
from scripts.test_cnn_sv35_du_summary import synthetic

run = ev.run


class Old90(unittest.TestCase):
    def test_plans(self):
        if not run.MANIFEST.exists():
            self.skipTest("requires sampled draws")
        report = ev.read(run.MANIFEST)
        self.assertEqual(report["manifest"], ev.sha(run.p4.SPLIT_INFO))
        self.assertEqual(report["script"], ev.sha(run.sample.__file__))
        for seed, spec in report["suffix"].items():
            plans = {}
            for arm, info in spec["arms"].items():
                path = run.PLAN / f"{arm}{seed}.npz"
                self.assertEqual(info["sha256"], ev.sha(path))
                plans[arm] = run.exp.schedule.unpack(path)
                self.assertEqual(run.train.plan_digest(plans[arm]), info["digest"])
                self.assertEqual(len(plans[arm]), 7042)
            common = 0
            for a, b, c in zip(plans["Old90"], plans["F"], plans["P"], strict=True):
                self.assertEqual(a[0], b[0])
                self.assertEqual(a[0], c[0])
                for k in (1, 2, 3):
                    self.assertTrue(np.array_equal(a[k], b[k]) and np.array_equal(a[k], c[k]))
                self.assertTrue(np.array_equal(np.sort(b[4]), np.sort(c[4])))
                common += int(np.sum((b[4] == 0) & (c[4] == 0)))
            self.assertEqual(common, spec["overlap"])
            self.assertEqual(spec["arms"]["F"]["counts"], spec["arms"]["P"]["counts"])
            if seed == "0":
                self.assertEqual(spec["arms"]["Old90"]["digest"], ev.read(ev.folder("L", 0)/"config.json")["plan"])

    def test_metrics(self):
        cv, d, rng = synthetic()
        ds = cv.val
        scores = {}
        for arm in ("O", "Old50", *ev.ARMS):
            members = {s: np.stack([d + rng.normal(size=len(d)), rng.normal(scale=.2, size=len(d))])
                       for s in ev.ev.SEEDS}
            members["ensemble"] = np.mean(list(members.values()), axis=0)
            scores[arm] = members
            if arm != "O":
                scores[arm+"d"] = {s: np.stack([p, np.zeros_like(p)]) for s, (p, _) in members.items()}
        with (patch.object(ev, "load", return_value=(scores, {})), patch.object(ev.budget.ha.study, "DRAWS", 10),
              patch("builtins.print")):
            fit = ev.compute(ds, {}, cv.family, False)
            ds.split = "test"
            with patch.object(ev.budget, "validate", side_effect=ValueError):
                result = ev.compute(ds, {}, cv.family, False, fit)
            with self.assertRaises(ValueError):
                ev.compute(ds, {}, cv.family, False)
        json.dumps(result, allow_nan=False)
        for row in (fit, result):
            single = row["metrics"]["single"]["all"]["metrics"]
            mean = np.mean([row["members"][s]["means"]["F.sat"] for s in ev.ev.SEEDS])
            self.assertAlmostEqual(single["F.sat"], mean)
            self.assertEqual(single["F.acc"], single["Fd.acc"])
            self.assertIn("F.sat-P.sat", row["metrics"]["ensemble"]["all"]["contrasts"])


if __name__ == "__main__":
    unittest.main()
