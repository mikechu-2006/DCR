"""Small checks for the parameter-aggregation trial and the untouched seed protocol."""

import copy
import unittest

import numpy as np
import torch

from scripts import cnn_sv35_merge_train as merge
from scripts import cnn_sv35_extra_seeds as extra
from scripts.cnn_sv35_merge_summary import geometry


class AveragingTests(unittest.TestCase):
    def setUp(self):
        self.stats = dict(mean=[0.0] * 20, std=[1.0] * 20)
        self.model = merge.base.NoSV("H60", 0, self.stats)
        self.states = [
            merge.base.NoSV("H60", i, self.stats).state_dict() for i in range(3)
        ]
        for i, st in enumerate(self.states):
            st["od_slope"].fill_(0.2 * i)

    def test_parameter_mean(self):
        updated = merge.averaged(self.model, self.states)
        self.assertAlmostEqual(updated.od_slope.item(), 0.2)
        for key, param in updated.named_parameters():
            expected = sum(st[key].double() / 3 for st in self.states)
            torch.testing.assert_close(param, expected.float(), rtol=1e-6, atol=1e-9)
        self.assertFalse(updated.local.conv1.weight[:, 12:].count_nonzero())
        self.assertEqual(self.states[0]["od_slope"].item(), 0)

    def test_singleton_identity(self):
        model = merge.averaged(self.model, self.states[:1])
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, self.states[0][k]))
        for v in geometry([self.states[0]] * 3).values():
            np.testing.assert_allclose(v["cosines"], 1)
            self.assertAlmostEqual(v["retained_norm"], 1)
        self.assertFalse(merge.train.optimizer_for(model, "joint").state)

    def test_reject_wrong_buffers_and_nonfinite(self):
        for field, value in (
            ("attention.std", 2.0),
            ("od_slope", float("nan")),
            ("local.conv1.weight", 1.0),
        ):
            with self.subTest(field):
                changed = copy.deepcopy(self.states[0])
                changed[field].fill_(value)
                with self.assertRaises(ValueError):
                    merge.averaged(self.model, [changed, *self.states])

    def test_recipe_scope(self):
        prev = merge.base.schedules()
        output = merge.base.OUTPUT
        with extra.original_recipe(3):
            self.assertEqual(merge.base.schedules()[:3], prev)
            self.assertEqual(merge.base.schedules()[4][-1], (5349, 300007))
            self.assertNotEqual(merge.base.OUTPUT, output)
        self.assertEqual(merge.base.schedules(), prev)
        self.assertEqual(merge.base.OUTPUT, output)

    def test_new_seed_schedule(self):
        for seed, (warm, end, sha) in extra.EXTRA.items():
            plan = merge.job.p4.training_plan(seed)
            counts = np.cumsum([len(row[1]) for row in plan])
            self.assertEqual(len(plan), end[0])
            self.assertEqual(merge.train.plan_digest(plan), sha)
            self.assertTrue(
                counts[warm[0] - 2] < 100000 <= counts[warm[0] - 1] == warm[1]
            )
            self.assertTrue(counts[-2] < 300000 <= counts[-1] == end[1])


if __name__ == "__main__":
    unittest.main()
