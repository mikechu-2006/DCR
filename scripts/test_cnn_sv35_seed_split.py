"""Budget and calibration invariants for the three-way H60 comparison."""

from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import torch

from scripts import cnn_sv35_seed_split as run, cnn_sv35_seed_split_summary as summary


class SplitTests(unittest.TestCase):
    def test_whole_batches_preserve_stages_and_order(self):
        def pairs(items):
            return sum(len(x[1]) for x in items)

        # Repeated sample IDs are intentional, the batch positions are distinct.
        for warm, total in ((1772, 5326), (1770, 5314), (1771, 5318)):
            plan = [([i % 7], np.arange(i % 3 + 1)) for i in range(total)]
            schedule = [((warm, pairs(plan[:warm])), (total, pairs(plan)))]
            ctx = (
                None,
                None,
                None,
                plan,
                None,
                dict(seed=0, schedule_sha256=run.job.train.plan_digest(plan)),
            )
            with patch.object(run.job.base, "schedules", return_value=schedule):
                members = summary.verify_budget(ctx)
            for stage, items in enumerate((plan[:warm], plan[warm:])):
                parts = [m[stage] for m in members]
                self.assertEqual(sum(pairs(p) for p in parts), pairs(items))
                self.assertEqual(
                    [id(parts[i % 3][i // 3]) for i in range(len(items))],
                    [id(p) for p in items],
                )

    def test_invalid_split(self):
        for n, warm, idx in ((9, 3, 3), (10, 2, 1), (7, 5, 0)):
            with self.assertRaises(ValueError):
                run.partition(list(range(n)), warm, idx)

    def test_joint_inherits_only_own_cnn_and_od(self):
        stats = dict(mean=[0.0] * 20, std=[1.0] * 20)
        ctx = (stats, {})
        seen = set()
        for i in run.MEMBERS:
            warm = run.stage_model(ctx, i, "warm")
            with torch.no_grad():
                warm.od_slope.fill_(0.25 * i)
                warm.local.conv1.bias.add_(0.5)
            joint = run.stage_model(ctx, i, "joint", warm)
            self.assertEqual(
                run.job.rf.old.state_digest(warm.local),
                run.job.rf.old.state_digest(joint.local),
            )
            self.assertEqual(joint.od_slope.item(), 0.25 * i)
            self.assertIsNone(warm.attention)
            self.assertEqual(joint.field, 6001)
            seen.add(run.job.rf.old.state_digest(joint.attention))
        self.assertEqual(len(seen), 3)
        with self.assertRaises(ValueError):
            run.stage_model(ctx, 0, "joint")

    def test_calibrate_members_before_logit_average(self):
        scores = np.array([[0.0, 2.0, 3.0], [0.0, -1.0, 1.0], [0.0, -1.0, -2.0]])
        ds = SimpleNamespace(
            y=np.array([0.0, 1.0]),
            ia=np.array([0, 1]),
            ib=np.array([1, 2]),
            weight=np.ones(2),
        )

        def fit(s, include_length):
            beta = np.array([1.0 + abs(s[1]), 1.0 + abs(s[2])])
            z = np.diff(s) * beta
            return dict(global_beta=beta, global_loss=np.logaddexp(0, z) - ds.y * z)

        row, _ = summary.budget.val_row(SimpleNamespace(val=ds, crossfit=fit), scores)
        z = np.diff(scores) * np.array([[3, 4], [2, 2], [2, 3]])
        actual = z.mean(0)
        np.testing.assert_allclose(
            row["oof_mean"], np.logaddexp(0, actual) - ds.y * actual
        )
        self.assertFalse(np.allclose(row["oof_mean"], row["score_avg_refit"]))
        self.assertFalse(np.allclose(row["oof_mean"], row["oof"]))


if __name__ == "__main__":
    unittest.main()
