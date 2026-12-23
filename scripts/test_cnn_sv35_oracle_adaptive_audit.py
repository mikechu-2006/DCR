"""Independent stopping and artifact checks for the M adaptive schedules."""

from dataclasses import asdict
import unittest
from unittest.mock import patch

import numpy as np

from scripts import cnn_sv35_oracle_adaptive_audit as audit


def trace(losses):
    policy = audit.task.Policy(losses[0])
    rows = [dict(train=losses[0], policy=asdict(policy))]
    for value in losses[1:]:
        before = policy.rate
        policy.observe(value)
        rows.append(dict(train=value, rate=before, policy=asdict(policy)))
    return dict(config={}, records=rows)


class AdaptiveAuditTests(unittest.TestCase):
    def test_plateau_and_completion(self):
        t = trace([0.5] * 16)
        rows = t["records"]
        self.assertTrue(audit.replay_policy(rows))
        self.assertEqual(
            [r["rate"] for r in rows[1:]], [v for v in audit.RATES for _ in range(3)]
        )
        marker = dict(config={}, trace="hash", end=rows[-1], best=rows[0])
        self.assertTrue(audit.verify_end(t, marker, "hash", False))
        with self.assertRaises(ValueError):
            audit.verify_end(t, marker, "wrong", True)
        with self.assertRaises(ValueError):
            audit.verify_end(t, None, "hash", True)
        with self.assertRaises(ValueError):
            audit.replay_policy(rows + [rows[-1]])

    def test_progress_can_accumulate(self):
        t = trace([0.5, 0.4999, 0.4998, 0.4997])
        self.assertFalse(audit.verify_end(t, None, "hash", True))
        self.assertEqual(t["records"][-1]["policy"]["reference"], 0.4997)
        self.assertEqual(t["records"][-1]["policy"]["level"], 0)
        with self.assertRaises(ValueError):
            audit.verify_end(t, None, "hash", False)
        t["records"][-1]["rate"] = 0.3
        with self.assertRaises(ValueError):
            audit.replay_policy(t["records"])

    def test_floor_uses_local_anchor(self):
        rows = trace([0.4] + [0.52] * 12 + [0.519, 0.518, 0.518])["records"]
        self.assertFalse(audit.replay_policy(rows))
        self.assertEqual(rows[-1]["policy"]["reference"], 0.518)
        rows[-1]["policy"]["stopped"] = True
        with self.assertRaises(ValueError):
            audit.replay_policy(rows)

    def test_labels_and_sample_prefix(self):
        item = (
            [1, 2],
            np.array([0]),
            np.array([1]),
            np.array([1.0], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
        )
        plan = [item] * 6
        teacher = ({1: 0.1, 2: 0.2}, {1: True, 2: True})
        raw = audit.job.train.plan_digest([item])
        soft = audit.job.train.plan_digest([audit.run.relabel(item, "soft", *teacher)])
        self.assertNotEqual(raw, soft)

        def start():
            return dict(step=5, pairs=5, prefix=audit.job.train.plan_digest(plan[:5]))

        def end(actual):
            return dict(
                step=6,
                pairs=6,
                prefix=audit.job.train.plan_digest(plan),
                plan=raw,
                actual=actual,
            )

        traces = dict(
            bt=dict(records=[start(), end(raw)]),
            soft=dict(records=[start(), end(soft)]),
        )
        with patch.object(audit, "CHECK", 1):
            audit.verify_draws(traces, plan, teacher)
            traces["soft"]["records"][-1]["actual"] = raw
            with self.assertRaises(ValueError):
                audit.verify_draws(traces, plan, teacher)
            traces["soft"]["records"] = [start()]
            audit.verify_draws(traces, plan, teacher)
            traces["bt"]["records"][-1]["prefix"] = "broken"
            with self.assertRaises(ValueError):
                audit.verify_draws(traces, plan, teacher)


if __name__ == "__main__":
    unittest.main()
