"""Checks for the no-ceiling SV35 split and its immutable capped reference."""
from itertools import combinations
import unittest

import numpy as np
import pandas as pd

from dcr import cnn_p4 as capped, cnn_p4_nocap as p4
from scripts.cnn_make_p4_nocap import CAP, FLOOR, SEGMENT, segment_ids


class WindowIDs(unittest.TestCase):
    def test_clock_starts_before_chart_or_score_selection(self):
        # Deliberately unsorted. Three eligible accounts, a skipped period and a
        # higher ID that fails the original 20-play minimum.
        days = [0] * 18 + [179, 180]
        raw = pd.DataFrame({
            "player_id": np.repeat([9, 2, 4, 99], [20, 20, 20, 19]),
            "timestamp": pd.Timestamp("2020-02-01") + pd.to_timedelta(
                days + [0] * 19 + [361] + [0] * 20 + [0] * 19, unit="D"
            ),
        }).sample(frac=1, random_state=2)
        first, ids = segment_ids(raw)
        self.assertEqual(set(first.index), {2, 4, 9})
        self.assertEqual(ids.set_index(SEGMENT).player_id.to_dict(),
                         {(2, 0): 2, (2, 2): 10, (4, 0): 4, (9, 0): 9, (9, 1): 11})


class NoCapSV35(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = p4.load_records()
        cls.charts = p4.chart_table()
        cls.expected = {
            "train": (372672, 9781009, 2067162),
            "val": (31275, 234979, 50523),
            "test": (129712, 1302327, 364200),
        }

    def test_reapply_original_ceiling(self):
        self.assertNotEqual(p4.SPLIT, capped.SPLIT)
        self.assertNotEqual(p4.RUN_DIR, capped.RUN_DIR)
        self.assertIs(p4.ChartCache, capped.ChartCache)
        self.assertEqual(p4.manifest()["parent_rows_sha256"], capped.manifest()["rows_sha256"])
        self.assertTrue(self.rows.loss.astype(float).lt(FLOOR).all())
        self.assertTrue(self.rows.n_plays.ge(2).all())
        self.assertFalse(self.rows.duplicated(["player_id", "beatmap_id"]).any())
        self.assertEqual(len(self.rows), 533659)
        self.assertEqual(self.rows.loss.astype(float).lt(CAP).sum(), 155999)
        old = capped.load_records()
        pd.testing.assert_frame_equal(self.rows.iloc[:len(old)], old, check_exact=True)
        pd.testing.assert_frame_equal(
            self.rows[self.rows.loss.astype(float) >= CAP].reset_index(drop=True), old, check_exact=True
        )
        ids = self.rows[[*SEGMENT, "player_id"]].drop_duplicates()
        self.assertFalse(ids.duplicated(SEGMENT).any())
        self.assertTrue(ids.player_id.is_unique)
        self.assertTrue(self.rows.beatmap_id.map(self.charts.split).equals(self.rows.split))

    def test_partition_counts_and_no_leakage(self):
        blocks = {}
        for part, expected in self.expected.items():
            now = p4.load_records(part)
            old = capped.load_records(part)
            pd.testing.assert_frame_equal(
                now, self.rows[self.rows.split == part].reset_index(drop=True), check_exact=True
            )
            pd.testing.assert_frame_equal(now.iloc[:len(old)], old, check_exact=True)
            for key in ("beatmap_id", "player_id_base"):
                self.assertEqual(set(old[key]), set(now[key]))
            blocks[part] = now.assign(family=now.beatmap_id.map(self.charts.beatmapset_id))
            g = now.groupby("player_id").size()
            k = now.loss.astype(float).le(np.log1p(-.965)).groupby(now.player_id).sum()
            self.assertEqual((len(now), (g*(g-1)//2).sum(), (k*(g-k)).sum()), expected)
        for a, b in combinations(blocks.values(), 2):
            for k in ("player_id_base", "player_id", "beatmap_id", "family"):
                self.assertTrue(set(a[k]).isdisjoint(b[k]))

    def test_rebuilt_pair_labels_weights_and_dan(self):
        for part in ("val", "test"):
            ds = p4.evaluation(part)
            self.assertEqual(ds.ids, sorted(capped.load_records(part).beatmap_id.unique()))
            g = ds.rows.groupby("player_id", sort=False)
            sizes = g.size().to_numpy()
            n = sizes[sizes >= 2]
            np.testing.assert_array_equal(ds.weight, np.repeat(2. / (n-1), n*(n-1)//2))
            # Reconstruct record positions independently of the common pair helper.
            chunks = [idx[np.array(np.triu_indices(len(idx), 1))] for idx in g.indices.values() if len(idx) > 1]
            a, b = np.concatenate(chunks, axis=1)
            loss = ds.rows.loss.to_numpy(float)
            chart = ds.rows.beatmap_id.map(ds.pos).to_numpy()
            np.testing.assert_array_equal(ds.ia, chart[a])
            np.testing.assert_array_equal(ds.ib, chart[b])
            np.testing.assert_array_equal(ds.y, .5 + .5*np.sign(loss[b] - loss[a]))
            passed = loss <= np.log1p(-.965)
            keep = passed[a] ^ passed[b]
            dan = p4.evaluation(part, dan=True)
            for field in ("ia", "ib", "y", "weight"):
                np.testing.assert_array_equal(getattr(dan, field), getattr(ds, field)[keep])
            np.testing.assert_array_equal(dan.account, np.unique(ds.account[keep], return_inverse=True)[1])
            if part == "test":
                for obj in (ds, dan):
                    with self.assertRaisesRegex(ValueError, "validation"):
                        obj.evaluate(dict.fromkeys(ds.ids, 0.))

    def test_training_draws(self):
        allowed = set(p4.load_records("train").beatmap_id)
        for seed in range(3):
            plan = p4.training_plan(seed)
            self.assertTrue(all(allowed.issuperset(ids) for ids, *_ in plan))
            seen = np.cumsum([0] + [len(label) for _, _, _, label, _ in plan])
            spec = p4.manifest()["plans"][str(seed)]
            for budget, phase in [(100000, "warm"), (300000, "end")]:
                pos = int(np.searchsorted(seen, budget))
                self.assertEqual([pos, seen[pos]], spec[phase])
            self.assertNotEqual(spec["sha256"], capped.manifest()["plans"][str(seed)]["sha256"])


if __name__ == "__main__":
    unittest.main()
