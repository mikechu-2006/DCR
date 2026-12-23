"""Training-only diagnostics for score-cap exposure, masking and deterministic replay."""
from itertools import combinations, islice
import json
import unittest

import numpy as np
import pandas as pd
import torch

from dcr import cnn_history_data
from scripts import cnn_sv35_nocap_budget_plan as sample, cnn_sv35_nocap_joint_u as joint
from scripts.test_cnn_sv35_du_train import FakeInputs


def fixture():
    n = 13
    return pd.DataFrame(dict(split=["train"]*n, player_id=[4]*8+[7]*5,
                             beatmap_id=list(range(8))+list(range(5)),
                             loss=np.log1p(-np.array([.965, .98, .999, .91, .996, .994, .97, .995,
                                                       .99, .98, .96, .94, .99]))))


class Budget(unittest.TestCase):
    def test_leave_pair_out(self):
        rows = fixture()
        scores = pd.Series([3., 8., 9., 2., 6., 2., 4., 6.])
        flags = sample.easy_flags(rows, scores)
        self.assertTrue(flags[0] and flags[3])
        self.assertFalse(flags[8])
        for ids in rows.groupby("player_id").indices.values():
            for a, b in combinations(ids, 2):
                other = rows.loc[np.setdiff1d(ids, [a, b])]
                cutoff = max(scores[rows.beatmap_id[a]], scores[rows.beatmap_id[b]]) + 3
                passed = (other.loss <= sample.PASS) & (other.beatmap_id.map(scores) >= cutoff)
                self.assertEqual(flags[a] & flags[b], passed.sum() >= 3)
        # Cross both the ceiling and the 96.5% threshold on the two targets.
        rows.loc[[0, 3], "loss"] = np.log1p(-np.array([.91, .999]))
        f = sample.easy_flags(rows, scores)
        self.assertTrue(f[0] & f[3])
        with self.assertRaises(ValueError):
            sample.easy_flags(rows, scores, 0.)

    def test_replay_and_strata(self):
        rows = fixture()
        orig = cnn_history_data.sample_plan(rows, 0, 9500)
        replay = list(islice(sample.replay(rows, np.arange(len(rows)) % 2 == 1, 0), len(orig)))
        self.assertEqual(sample.train.plan_digest(orig), sample.train.plan_digest([x[0] for x in replay]))
        rng = np.random.default_rng(141)
        for item, group, mask in replay:
            w = item[4]
            control = sample.placebo(mask, group, w, rng)
            self.assertEqual(sorted(zip(group[mask], w[mask])), sorted(zip(group[control], w[control])))

    def test_zero_weight_has_no_effect(self):
        x = FakeInputs()
        ids, a, b = [3, 1, 2, 4], [0, 1, 3], [2, 3, 0]
        outputs = []
        for y in ([1., 0., .5], [1., 1., .5]):
            m = joint.exp.base.NoSV("H60", 0, dict(mean=[0.]*20, std=[1.]*20))
            joint.exp.attach(m, "B")
            joint.exp.attach(m, "U")
            opt = joint.exp.optimizer(m, "extension")
            step = joint.step(m, opt, x, (ids, a, b, y, [.3, 0., .7]), torch.device("cpu"), 80)
            outputs.append((step, joint.job.rf.old.state_digest(m)))
        self.assertEqual(outputs[0], outputs[1])

    def test_serialized_schedules(self):
        path = sample.PLAN / "budget.json"
        if not path.exists():
            self.skipTest("Requires the emitted training plans")
        report = json.loads(path.read_text())
        p = report["plans"]
        before = report["prefix"]["counts"][0]
        self.assertLess(abs(before+p["N"]["counts"][0]-report["old_target"]), 60)
        self.assertEqual(p["N"]["steps"], p["L"]["steps"])
        self.assertGreater(p["N"]["retained"], p["F"]["retained"])
        self.assertEqual(p["F"]["counts"], p["P"]["counts"])
        self.assertEqual(p["F"]["mass"], p["P"]["mass"])
        plans = {a: sample.base.unpack(sample.PLAN / f"{a}.npz") for a in ("N", "F", "P")}
        common = 0
        for n, f, r in zip(*plans.values(), strict=True):
            for other in [f, r]:
                self.assertEqual(other[0], n[0])
                for j in (1, 2, 3):
                    self.assertTrue(np.array_equal(n[j], other[j]))
            self.assertTrue(np.array_equal(np.sort(f[4]), np.sort(r[4])))
            common += int(((f[4] == 0) & (r[4] == 0)).sum())
        self.assertEqual(common, report["common_rejected"])


if __name__ == "__main__":
    unittest.main()
