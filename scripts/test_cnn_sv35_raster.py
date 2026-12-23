"""CPU-only reference, phase replay, soft boundary and archive checks."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from dcr import cnn_sv35_raster as raster


def chart(tail):
    return f"""osu file format v14
[General]
Mode:3
[Difficulty]
CircleSize:4
OverallDifficulty:7
[TimingPoints]
0,400,4,2,1,70,1,0
[HitObjects]
64,192,0,1,0,0:0:0:0:
192,192,15,128,0,25:0:0:0:0:
448,192,15,1,0,0:0:0:0:
320,192,57,128,0,92:0:0:0:0:
64,192,{tail},1,0,0:0:0:0:
""".encode()


class RasterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rows, self.reference = [], {}
        for key, tail, split in [(1, 122, "train"), (2, 411, "train"), (3, 290, "val")]:
            data = chart(tail)
            path = self.root / f"{key}.osu"
            path.write_bytes(data)
            self.reference[key] = raster.p4.history._rasterize(path)
            rows.append((key, split, 5, hashlib.md5(data).hexdigest()))
        table = pd.DataFrame(rows, columns=["beatmap_id", "split", "notes", "checksum"])
        meta = patch.object(raster.p4, "chart_table", return_value=table.set_index("beatmap_id"))
        digest = patch.object(raster.p4, "manifest", return_value={"chart_table_sha256": "fixture"})
        for mocked in (meta, digest):
            mocked.start()
            self.addCleanup(mocked.stop)
        self.source = SimpleNamespace(frames={i: len(x[0]) for i, (x, _, _) in self.reference.items()})

    def cache(self, **kwargs):
        return raster.RasterCache(source=self.source, osu_dir=self.root, **kwargs)

    def test_original_inputs(self):
        cache = self.cache()
        x, _, p, lengths = cache.batch([1, 2])
        self.assertEqual(x.shape, (2, 20, 60))
        self.assertEqual(p.shape, (2, 30))
        for i, key in enumerate([1, 2]):
            raw, _, weights = self.reference[key]
            self.assertEqual(lengths[i].item(), raw.shape[1])
            np.testing.assert_array_equal(x[i, :12, :lengths[i]], raw[:12])
            np.testing.assert_array_equal(p[i, :len(weights)], weights)
            self.assertEqual(x[i, :, lengths[i]:].count_nonzero(), 0)
            self.assertEqual(p[i, len(weights):].count_nonzero(), 0)

    def test_phase_replay_and_validation(self):
        cache = self.cache(seed=3, jitter=True)
        zero = cache.batch([1, 3])
        phases = []
        for step in range(200):
            cache.set_step(step)
            phases.append(cache.offset_ms(1))
            self.assertEqual(cache.offset_ms(3), 0)
        self.assertEqual(set(phases), set(range(20)))
        step = phases.index(19)
        cache.set_step(step)
        mixed = cache.batch([1, 3])
        self.assertGreater(mixed[-1][0], zero[-1][0])
        cache.set_step(None)
        self.assertTrue(torch.equal(cache.batch([1, 3])[0], zero[0]))
        cache.set_step(step)
        reordered = cache.batch([3, 1])
        for f in (0, 2, 3):
            self.assertTrue(torch.equal(mixed[f], reordered[f].flip(0)))
            self.assertTrue(torch.equal(mixed[f][1], zero[f][1]))
        isolated = cache.batch([1])
        self.assertTrue(torch.equal(isolated[0][0], mixed[0][0, :, :isolated[0].shape[2]]))
        with self.assertRaises(ValueError):
            cache.set_step(-1)

    def test_soft_centers_holds_and_separate_pool(self):
        x, _, p, lengths = self.cache(soft=True).batch([1])
        _, _, old_p, _ = self.cache().batch([1])
        self.assertTrue(torch.equal(p, old_p))
        # 15 ms interpolates between 10 and 20 ms, with the same Gaussian
        # shape as before. Short holds ending on ties retain fractional duration.
        k = raster._KERNEL
        self.assertAlmostEqual(x[0, 1, 1].item(), (k[3] + k[2]) / 2, places=6)
        self.assertAlmostEqual(x[0, 9, 2].item(), (k[3] + k[2]) / 2, places=6)
        np.testing.assert_allclose(x[0, 5, 1:4], [.5, .5, 0])
        np.testing.assert_allclose(x[0, 6, 5:11], [.3, 1, 1, 1, .2, 0])
        sx, _, sp, sl = self.cache(soft=True, soft_pool=True).batch([1])
        self.assertTrue(torch.equal(x, sx))
        self.assertTrue(torch.equal(lengths, sl))
        # Chord at 15 ms straddles two tokens. 122 ms is the final, rounded
        # sample. Its right support must not leak into a masked token.
        np.testing.assert_allclose(sp[0, :7], [2, 1, .3, .7, 0, 0, 1])
        self.assertAlmostEqual(sx[0, 0, 12].item(), 1.0)

    def test_every_phase_mass_and_padding(self):
        for soft in (True, False):
            for soft_pool in (True, False):
                cache = self.cache(seed=0, soft=soft, soft_pool=soft_pool, jitter=True)
                for t in range(20):
                    with patch.object(cache, "offset_ms", return_value=t):
                        x, _, p, lengths = cache.batch([1, 2])
                    self.assertTrue(torch.isfinite(x).all())
                    self.assertTrue((x[:, 4:] <= 1).all())
                    self.assertTrue((x >= 0).all())
                    np.testing.assert_allclose(p.sum(1), [5, 5], atol=1e-6)
                    for j, n in enumerate(lengths):
                        self.assertEqual(x[j, :, n:].count_nonzero(), 0)
                        self.assertEqual(p[j, (n + 1) // 2:].count_nonzero(), 0)

    def test_archive_without_raw_files_or_old_cache(self):
        output = self.root / "events.npz"
        raster.pack(output, osu_dir=self.root)
        orig = self.cache(soft=True).batch([2, 1])
        with patch.object(raster.p4, "ChartCache", side_effect=AssertionError):
            loaded = raster.RasterCache(archive=output, osu_dir=self.root / "missing", soft=True)
            for i in (0, 2, 3):
                self.assertTrue(torch.equal(orig[i], loaded.batch([2, 1])[i]))
        with patch.object(raster.p4, "manifest", return_value={"chart_table_sha256": "other"}):
            with self.assertRaises(ValueError):
                raster.RasterCache(archive=output)
        (self.root / "2.osu").write_bytes(b"wrong revision")
        with self.assertRaisesRegex(ValueError, "incorrect chart revision"):
            self.cache().batch([2])


if __name__ == "__main__":
    unittest.main()
