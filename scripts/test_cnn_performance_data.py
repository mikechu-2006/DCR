"""Check the Performance draws against the locked P4 training pairs."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_data as data  # noqa: E402
from dcr.cnn_history_train import plan_digest  # noqa: E402
from dcr.cnn_performance_data import sample_plan  # noqa: E402


class PerformanceDataTest(unittest.TestCase):
    def test_draw_identity_with_repeated_charts_ties_and_singletons(self):
        rows = pd.DataFrame({
            "split": ["train"] * 10 + ["val"] * 2,
            "player_id": [1, 1, 2] + [3] * 7 + [4, 4],
            "beatmap_id": [1, 2, 90, 1, 2, 3, 4, 5, 6, 7, 91, 92],
            "loss": np.log([.01, .01, .05, .02, .03, .04, .05, .06, .07, .08, .02, .04]),
        }).sample(frac=1, random_state=5)
        seed, budget = 3, 500
        expected = data.sample_plan(rows, seed, budget)
        plan, extra = sample_plan(rows, seed, budget)
        self.assertEqual(plan_digest(expected), plan_digest(plan))
        self.assertEqual(len(plan), len(extra))
        rng = np.random.default_rng(seed)
        seen = set()
        for step, draws in zip(plan, extra, strict=True):
            ids, ia, ib, y, _ = step
            row_index, gap, group, group_size = draws
            self.assertEqual(gap.dtype, np.float32)
            for arr in (row_index, group, group_size):
                self.assertEqual(arr.dtype, np.int64)
            np.testing.assert_array_equal(group, np.repeat(np.arange(4), group_size))
            players = rng.choice([1, 3], size=4, replace=True, p=[2/9, 7/9])
            offset = 0
            for g, player in enumerate(players):
                k = 2 if player == 1 else 6
                self.assertEqual(group_size[g], k)
                seen.add(k)
                chart = rng.choice(2 if player == 1 else 7, k, replace=False) + 1
                expected_gap = (.01 if player == 1 else (chart + 1) / 100)
                obs = row_index[group == g]
                np.testing.assert_array_equal(np.asarray(ids)[obs], chart)
                np.testing.assert_allclose(gap[group == g], expected_gap)
                i, j = np.triu_indices(k, 1)
                sl = slice(offset, offset + len(i))
                np.testing.assert_array_equal(ia[sl], obs[i])
                np.testing.assert_array_equal(ib[sl], obs[j])
                np.testing.assert_array_equal(y[sl], .5 if player == 1 else (chart[i] < chart[j]))
                offset += len(i)
            self.assertEqual(offset, len(y))
        self.assertEqual(seen, {2, 6})

    def test_invalid_observations(self):
        rows = pd.DataFrame({"split": "train", "player_id": [1, 1],
                             "beatmap_id": [1, 2], "loss": [-3., -4.]})
        with self.assertRaisesRegex(ValueError, "No comparable"):
            sample_plan(rows.iloc[:1], 0, 1)
        with self.assertRaisesRegex(ValueError, "unique"):
            sample_plan(rows.assign(beatmap_id=1), 0, 1)
        for loss in [0., np.nan, -np.inf]:
            with self.assertRaisesRegex(ValueError, "ACC"):
                sample_plan(rows.assign(loss=loss), 0, 1)

    @unittest.skipUnless(data.SPLIT.exists(), "requires the private CNN P4 training table")
    def test_train_only_locked_schedules(self):
        train = pd.read_parquet(data.SPLIT, filters=[("split", "=", "train")],
                                columns=["split", "player_id", "beatmap_id", "loss"])
        self.assertEqual(len(train), 264933)
        for seed, digest in enumerate(data.PLAN_DIGESTS):
            with self.subTest(seed=seed):
                plan, extra = sample_plan(train, seed)
                self.assertEqual(plan_digest(plan), digest)
                self.assertEqual(len(extra), len(plan))
                counts = np.array([size for _, _, _, size in extra])
                views = np.cumsum((counts * (counts - 1) // 2).sum(axis=1))
                warm = int(np.searchsorted(views, 100000))
                self.assertEqual(((warm + 1, views[warm]), (len(plan), views[-1])),
                                 data.SCHEDULES[seed])


if __name__ == "__main__":
    unittest.main()
