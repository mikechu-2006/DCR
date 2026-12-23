"""Plan and checkpoint boundaries for the 900k H60 experiment."""

import unittest
from unittest.mock import patch

import numpy as np

from scripts import cnn_sv35_opt_nine as run


class Plans(unittest.TestCase):
    def test_each_stage_restarts_round_robin(self):
        for parent in range(3):
            batches = [
                ([i], np.array([0]), np.array([0]), np.array([0.0]), np.array([1.0]))
                for i in range(25 + parent)
            ]
            sha = run.job.train.plan_digest(batches)
            pivot = 8 + parent
            manifest = {"plans": {str(parent): {"sha256": sha, "warm": [pivot, pivot]}}}
            ctx = (None, None, None, batches, dict(seed=parent, schedule_sha256=sha))
            with (
                patch.object(run.job.p4, "manifest", return_value=manifest),
                patch.object(
                    run.job.base,
                    "schedules",
                    return_value={
                        parent: ((pivot, pivot), (len(batches), len(batches)))
                    },
                ),
            ):
                for slot, (s, h) in enumerate(run.plans(ctx)):
                    self.assertEqual([x[0][0] for x in s], list(range(slot, pivot, 3)))
                    self.assertEqual(
                        [x[0][0] for x in h], list(range(pivot + slot, len(batches), 3))
                    )
                batches.reverse()
                with self.assertRaises(ValueError):
                    run.plans(ctx)

    def test_only_reuse_original_100k_runs(self):
        paths = {run.directory(i, rule) for rule in run.RULES for i in range(9)}
        self.assertEqual(len(paths), 18)
        self.assertEqual(run.directory(0, "fixed"), run.divide.short.ROOT / "0")
        self.assertEqual(
            run.directory(1, "sqrt"), run.divide.directory(3, "sqrt") / "1"
        )
        with self.assertRaises(ValueError):
            run.run(None, 2, None, "sqrt")
        with self.assertRaises(ValueError):
            run.directory(9, "fixed")

    def test_scale_uses_shortening_factor(self):
        ctx = ({"seed": 2},)
        with patch.object(run.divide.short, "config", return_value={}):
            c = run.config(ctx, 8, "warm", None, None, None, "sqrt")
            self.assertEqual(c["members"], 3)
            self.assertAlmostEqual(c["lr_scale"], np.sqrt(3))
            self.assertEqual(c["slot"], 2)
            with self.assertRaises(ValueError):
                run.config(ctx, 5, "joint", None, None, None, "fixed")


if __name__ == "__main__":
    unittest.main()
