"""Independent protocol checks on the local, non-public P4 record tables."""

from itertools import combinations
import unittest

import numpy as np
import pandas as pd

from dcr import cnn_history_data as source, cnn_p4 as p4
from dcr.cnn_dan_eval import target_set
from dcr.cnn_history_eval import EvalSet


class SV35(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = p4.load_records()
        cls.charts = pd.read_csv(p4.CHARTS).set_index(
            "beatmap_id", verify_integrity=True
        )

    def test_exact_subset_and_partitions(self):
        old = pd.read_parquet(source.SPLIT)
        keep = self.charts.exposed / self.charts.notes < 0.35
        pd.testing.assert_frame_equal(
            self.charts.loc[keep], p4.chart_table(), check_exact=True
        )
        expected = old.loc[old.beatmap_id.isin(keep.index[keep])].reset_index(drop=True)
        pd.testing.assert_frame_equal(self.rows, expected, check_exact=True)
        self.assertEqual(len(self.rows), 377660)
        counts = {
            "train": (232, 10761, 256459, 4920549, 1636054),
            "val": (60, 2053, 22084, 117450, 40296),
            "test": (65, 1292, 99117, 788061, 288509),
        }
        blocks = {}
        for split, target in counts.items():
            rows = p4.load_records(split)
            pd.testing.assert_frame_equal(
                rows,
                expected[expected.split == split].reset_index(drop=True),
                check_exact=True,
            )
            blocks[split] = rows.assign(
                family=rows.beatmap_id.map(self.charts.beatmapset_id)
            )
            n = rows.groupby("player_id").size()
            k = (
                (rows.loss.astype(float) <= np.log1p(-0.965))
                .groupby(rows.player_id)
                .sum()
            )
            actual = (
                (~keep & self.charts.split.eq(split)).sum(),
                rows.beatmap_id.nunique(),
                len(rows),
                (n * (n - 1) // 2).sum(),
                (k * (n - k)).sum(),
            )
            self.assertEqual(actual, target)
        for a, b in combinations(blocks.values(), 2):
            for key in ("player_id_base", "player_id", "beatmap_id", "family"):
                self.assertTrue(set(a[key]).isdisjoint(b[key]))

    def test_pair_order_weights_and_calibration(self):
        for split, expected in (("val", 40296), ("test", 288509)):
            full = p4.evaluation(split)
            dan = p4.evaluation(split, dan=True)
            n = full.rows.groupby("player_id", sort=False).size().to_numpy()
            n = n[n >= 2]
            np.testing.assert_array_equal(
                full.weight, np.repeat(2.0 / (n - 1), n * (n - 1) // 2)
            )
            # Reuse the frozen validation-only code solely to audit pair arrays.
            reference = target_set(EvalSet(full.rows.assign(split="val"), "val"))
            self.assertEqual(len(dan.y), expected)
            for key in ("ia", "ib", "y", "weight", "account"):
                np.testing.assert_array_equal(
                    getattr(dan, key), getattr(reference, key)
                )
            if split == "test":
                for ds in (full, dan):
                    with self.assertRaisesRegex(ValueError, "validation"):
                        ds.evaluate(dict.fromkeys(ds.ids, 0.0))

    def test_plans(self):
        train_ids = set(p4.load_records("train").beatmap_id)
        for seed in range(3):
            plan = p4.training_plan(seed)
            self.assertTrue(all(train_ids.issuperset(ids) for ids, *_ in plan))
            self.assertGreaterEqual(sum(len(x[3]) for x in plan), 300000)

    @unittest.skipUnless((source.CACHE_DIR / "index.json").exists(), "no parent cache")
    def test_cache(self):
        cache = p4.ChartCache()
        self.assertEqual(set(cache.ids), set(self.rows.beatmap_id))
        outside = self.charts.index[self.charts.excluded][0]
        with self.assertRaises(KeyError):
            cache.batch([outside])
        ids = [
            self.charts.index[(self.charts.split == s) & ~self.charts.excluded][0]
            for s in p4.PARTS
        ]
        _, _, mass, _ = cache.batch(ids)
        np.testing.assert_array_equal(mass.sum(1).numpy(), self.charts.loc[ids].notes)


if __name__ == "__main__":
    unittest.main()
