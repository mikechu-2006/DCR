#!/usr/bin/env python3
"""CPU checks for the full-chart cache and matched player sampling plan."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_data as data  # noqa: E402


HEADER = """osu file format v14
[General]
Mode: 3
[Difficulty]
CircleSize:4
[TimingPoints]
0,500,4,2,1,80,1,0
[HitObjects]
"""
NOTES = """64,192,199,1,0,0:0:0:0:
192,192,200,1,0,0:0:0:0:
320,192,206,128,0,420:0:0:0:0:
448,192,420,1,0,0:0:0:0:
"""


class ChartDataTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.a = self.path / "10.osu"
        self.b = self.path / "20.osu"
        self.a.write_text(HEADER + NOTES)
        self.b.write_text(HEADER + NOTES.splitlines()[0])
        self.items = [(int(path.stem), hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest())
                      for path in [self.a, self.b]]

    def test_two_time_grids_and_hold(self):
        x, history, mass = data._rasterize(self.a)
        self.assertEqual(x.shape, (20, 43))
        self.assertEqual(history.shape, (12, 43))
        # 199 ms rounds to 200 ms on the A20 grid, but enters history in [0,200).
        self.assertEqual(x[0, 20], 1.)
        self.assertGreater(x[1, 19], 0.)
        expected = np.zeros_like(history)
        expected[0, 19] = expected[3, 20] = expected[6, 20] = expected[9, 42] = 1
        expected[7, 20:42] = 1
        expected[8, 42] = 1
        np.testing.assert_array_equal(history, expected)
        np.testing.assert_array_equal(mass, np.bincount([10, 10, 10, 21]))
        # Suffix events may affect A20. They must leave earlier raw events intact.
        _, prefix, _ = data._rasterize(self.b)
        np.testing.assert_array_equal(history[:, :20], prefix[:, :20])

    def test_cache_and_resume(self):
        manifest = self.path / "manifest.csv"
        pd.DataFrame(self.items, columns=["beatmap_id", "checksum"]).to_csv(manifest, index=False)
        records = pd.DataFrame({"beatmap_id": [20, 10, 10]})
        expected = [data._rasterize(path) for path in (self.a, self.b)]
        for codec in ("raw", "lz4"):
            dest = self.path / codec
            with mock.patch.object(data, "load_records", return_value=records):
                data.build_cache(dest, 1, self.path, self.a, manifest, codec)
            cache = data.ChartCache(dest)
            self.assertEqual(cache.ids, [10, 20])
            self.assertEqual(cache.notes, {10: 4, 20: 1})
            x, h, p, lengths = cache.batch([10, 20])
            self.assertEqual(x.shape, (2, 20, 60))
            self.assertEqual(h.shape, (2, 12, 60))
            self.assertEqual(p.shape, (2, 30))
            self.assertEqual(lengths.dtype, torch.int64)
            self.assertEqual(lengths.tolist(), [43, 21])
            for tensor, kind in zip((x, h, p), range(3)):
                self.assertEqual(tensor.dtype, torch.float32)
                for idx in range(2):
                    ref = expected[idx][kind]
                    end = ref.shape[-1]
                    np.testing.assert_array_equal(tensor[idx, ..., :end].numpy(), ref)
                    self.assertEqual(tensor[idx, ..., end:].count_nonzero().item(), 0)
            for single, pair in zip(cache.batch([20])[:3], (x, h, p)):
                self.assertTrue(torch.equal(single[0], pair[1, ..., :single.shape[-1]]))
            # Never repair an invalid source with a previous cache entry.
            job = (dest, self.path, codec, 0, self.items)
            shard = cache.index["shards"][0]
            with mock.patch.object(data, "_rasterize", side_effect=AssertionError):
                self.assertEqual(data._build_shard(job), shard)
            del cache
            (dest / shard["file"]).write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "Truncated"):
                data.ChartCache(dest)
            self.assertEqual(data._build_shard(job), shard)
            self.a.write_text(HEADER)
            with self.assertRaisesRegex(ValueError, "10.osu.*checksum"):
                data._build_shard(job)
            with self.assertRaisesRegex(ValueError, "10.osu.*object counts"):
                data._rasterize(self.a)
            self.a.write_text(HEADER + NOTES)


class SamplingTests(unittest.TestCase):
    def test_mixed_groups_repeated_draws_and_ties(self):
        rows = pd.DataFrame({
            "split": ["train"] * 6 + ["val"] * 2,
            "player_id": [1, 1, 2, 2, 2, 3, 4, 4],
            "beatmap_id": [10, 30, 10, 20, 30, 50, 60, 70],
            "loss": [0., 0., 1., 2., 3., 4., 5., 6.],
        })
        groups = [np.array([10, 30]), np.array([10, 20, 30])]
        rng = np.random.default_rng(3)
        plan = data.sample_plan(rows.sample(frac=1, random_state=5), 3, budget=150)
        seen = 0
        for ids, ia, ib, y, weights in plan:
            self.assertLess(seen, 150)
            self.assertEqual(len(ids), len(set(ids)))
            self.assertAlmostEqual(weights.sum(dtype=np.float64), 1.)
            actual = list(zip(np.asarray(ids)[ia], np.asarray(ids)[ib], y, weights))
            expected = []
            for idx in rng.choice(2, size=4, replace=True, p=[.4, .6]):
                g = rng.choice(groups[idx], len(groups[idx]), replace=False)
                a, b = np.triu_indices(len(g), 1)
                for i, j in zip(a, b):
                    expected.append((g[i], g[j], .5 if idx == 0 else float(g[i] < g[j]),
                                     .25 / len(a)))
            np.testing.assert_allclose(actual, expected, atol=1e-8)
            seen += len(y)
        self.assertGreaterEqual(seen, 150)

    @unittest.skipUnless(data.LEGACY_SPLIT.exists(), "requires the fixed180 training table")
    def test_full_plan_against_published_budget(self):
        rows = data.load_records(data.LEGACY_SPLIT)
        scores = pd.read_csv(ROOT / "results/report/chart_scores.csv")
        for split in ("val", "test"):
            self.assertEqual(set(rows[rows.split == split].beatmap_id),
                             set(scores[scores.split == split].beatmap_id))
        expected = [
            [(1757, 100015), (2641, 150008), (5279, 300016)],
            [(1765, 100036), (2645, 150042), (5283, 300048)],
            [(1763, 100040), (2644, 150036), (5280, 300041)],
        ]
        for seed, checkpoints in enumerate(expected):
            plan = data.sample_plan(rows, seed)
            views = np.cumsum([len(item[1]) for item in plan])
            self.assertEqual(len(plan), checkpoints[-1][0])
            for stop, (n, pairs) in zip((100000, 150000, 300000), checkpoints):
                self.assertEqual(np.searchsorted(views, stop) + 1, n)
                self.assertEqual(views[n - 1], pairs)
            if seed == 0:
                self.assertEqual(sum(len(item[0]) for item in plan), 121277)
                table = ROOT / "results/fixed180_60s/n_frames.parquet"
                if table.exists():
                    frames = pd.read_parquet(table).set_index("beatmap_id").n_frames.to_dict()
                    self.assertEqual(sum(frames[i] for item in plan for i in item[0]), 2509698181)


if __name__ == "__main__":
    unittest.main(verbosity=2)
