"""Regression checks for the CNN development split, without scoring any models."""
from itertools import combinations
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_data as data  # noqa: E402
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from dcr.cnn_history_train import plan_digest  # noqa: E402
from scripts import cnn_history_make_p4 as builder  # noqa: E402


def training_ids(weights, fraction, seed):
    """Reproduce the five strata independently of the split builder."""
    weights = weights.sort_index()
    # Weight ranks define membership. The reference permutation starts from
    # ascending identifier order within each stratum, including tied weights.
    rank = weights.rank(method="first").astype("int64") - 1
    strata = (5 * rank) // len(weights)
    rng = np.random.default_rng(seed)
    selected = []
    for group in range(5):
        keys = weights.index[strata == group].to_numpy()
        selected.extend(rng.permutation(keys)[:round(fraction * len(keys))])
    return selected


@unittest.skipUnless(data.SPLIT.exists() and data.LEGACY_SPLIT.exists(),
                     "requires the fixed180 source and generated CNN P4 dataset")
class TestCNNP4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = pd.read_parquet(data.LEGACY_SPLIT)
        cls.rows = pd.read_parquet(data.SPLIT)
        cls.report = json.loads(data.SPLIT_INFO.read_text())
        cls.charts = pd.read_csv(data.MANIFEST).set_index("beatmap_id", verify_integrity=True)
        meta = pd.read_csv(builder.METADATA, usecols=["beatmap_id", "beatmapset_id", "checksum"])
        cls.meta = meta.set_index("beatmap_id", verify_integrity=True).loc[cls.charts.index]

    def test_pinned_dataset_is_default_and_reproducible(self):
        self.assertEqual(builder.OUTPUT, data.SPLIT)
        self.assertEqual(builder.REPORT, data.SPLIT_INFO)
        self.assertNotEqual(data.SPLIT, data.LEGACY_SPLIT)
        rows, report = builder.build()
        pd.testing.assert_frame_equal(rows, self.rows, check_exact=True)
        self.assertEqual(report, {k: v for k, v in self.report.items() if k != "rows_sha256"})
        self.assertEqual((report["split_seed"], report["player_seed"], report["family_seed"],
                          report["strata"], report["train_account_fraction"], report["train_family_fraction"]),
                         (1, 3, 4, 5, .75, .8))
        loaded = data.load_records()
        pd.testing.assert_frame_equal(loaded, rows[loaded.columns].astype({"loss": np.float64}),
                                      check_exact=True)

    def test_development_repartition_and_excluded_blocks(self):
        pd.testing.assert_series_equal(self.charts.checksum, self.meta.checksum)
        self.assertTrue((self.meta.beatmapset_id > 0).all())
        within = self.source.beatmap_id.isin(self.charts.index)
        dev = self.source.loc[within & self.source.split.isin(["train", "val"])].copy()
        self.assertEqual((len(dev), int((~within).sum())), (446045, 120))
        family = dev.beatmap_id.map(self.meta.beatmapset_id)
        accounts = training_ids(dev.groupby("player_id_base").size(), .75, 3)
        families = training_ids(dev.groupby(family).player_id_base.nunique(), .80, 4)
        pa, fa = dev.player_id_base.isin(accounts), family.isin(families)
        self.assertEqual((len(accounts), len(families)), (8300, 4390))
        dropped = {"train_account_val_set": int((pa & ~fa).sum()),
                   "val_account_train_set": int((~pa & fa).sum())}
        self.assertEqual(dropped, {"train_account_val_set": 69207, "val_account_train_set": 88789})
        self.assertEqual(dropped, self.report["excluded_cross_blocks"])
        expected = dev.loc[pa == fa].copy()
        expected["split"] = np.where(pa[pa == fa], "train", "val")
        actual = self.rows.loc[self.rows.split != "test"]
        self.assertEqual(actual.split.value_counts().to_dict(), {"train": 264933, "val": 23116})
        pd.testing.assert_frame_equal(expected.reset_index(drop=True), actual.reset_index(drop=True),
                                      check_exact=True)

    def test_independent_accounts_segments_charts_and_families(self):
        parts = self.rows.assign(family=self.rows.beatmap_id.map(self.meta.beatmapset_id))
        self.assertFalse(parts.family.isna().any())
        self.assertFalse(parts.duplicated(["player_id", "beatmap_id"]).any())
        self.assertTrue(parts.groupby("player_id").player_id_base.nunique().eq(1).all())
        for column in ("player_id_base", "player_id", "beatmap_id", "family"):
            groups = {s: set(rows[column]) for s, rows in parts.groupby("split")}
            for a, b in combinations(("train", "val", "test"), 2):
                with self.subTest(key=column, left=a, right=b):
                    self.assertTrue(groups[a].isdisjoint(groups[b]))

    def test_original_test_rows_pairs_and_weights(self):
        # Compare the raw source before any chart filtering, casting or sorting.
        original = self.source.loc[self.source.split == "test"].reset_index(drop=True)
        current = self.rows.loc[self.rows.split == "test"].reset_index(drop=True)
        pd.testing.assert_frame_equal(original, current, check_exact=True)
        old, new = EvalSet(original, "test"), EvalSet(data.load_records(), "test")
        self.assertEqual(new.coverage, old.coverage)
        self.assertEqual(new.coverage, dict(charts=1357, records=102782, pairs=838959,
                                            comparable_segments=11043, comparable_accounts=4309))
        self.assertEqual(new.ids, old.ids)
        for name in ("ia", "ib", "y", "account", "weight"):
            np.testing.assert_array_equal(getattr(new, name), getattr(old, name))
        n = original.groupby("player_id", sort=False).size().to_numpy()
        n = n[n >= 2]
        np.testing.assert_array_equal(new.weight, np.repeat(2. / (n - 1), n * (n - 1) // 2))
        self.assertAlmostEqual(float(new.weight.sum()), 97745.)

    def test_training_draws_and_split_lock(self):
        rows = data.load_records()
        training = set(rows.loc[rows.split == "train", "beatmap_id"])
        for seed, (budgets, expected) in enumerate(zip(data.SCHEDULES, data.PLAN_DIGESTS)):
            plan = data.sample_plan(rows, seed)
            self.assertEqual(plan_digest(plan), expected)
            self.assertTrue(all(training.issuperset(item[0]) for item in plan))
            seen = np.cumsum([0] + [len(item[1]) for item in plan])
            for limit, (step, count) in zip((100000, 300000), budgets):
                self.assertEqual(seen.searchsorted(limit), step)
                self.assertEqual(seen[step], count)
            self.assertEqual(len(plan), budgets[-1][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
