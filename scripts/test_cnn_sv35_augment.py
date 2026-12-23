"""Verify one reproducible training view per chart and optimizer step on CPU."""
from unittest import TestCase
from unittest.mock import patch

import torch

from dcr.cnn_sv35_mirror import mirror_lanes
from dcr.cnn_sv35_raster import RasterCache, pack
from scripts import cnn_sv35_augment_train as aug, test_cnn_sv35_raster as fixtures


class RandomViewTests(TestCase):
    def setUp(self):
        # Two train charts with hold tails, one validation chart.
        fixture = fixtures.RasterTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        archive = fixture.root / "events.npz"
        pack(archive, osu_dir=fixture.root)
        self.cache = aug.RandomView(archive, seed=0)
        self.other = aug.RandomView(archive, seed=1)
        self.reference = RasterCache(archive=archive)

    def test_mirror_and_jitter_are_train_only(self):
        cache = self.cache
        seen, other = set(), set()
        validation = self.reference.batch([3])
        for i in range(300):
            cache.set_step(i)
            self.other.set_step(i)
            phase = cache.offset_ms(1)
            flip = cache.reflected(1)
            seen.add((phase, flip))
            other.add((phase != self.other.offset_ms(1), flip != self.other.reflected(1)))
            self.assertEqual((cache.offset_ms(3), cache.reflected(3)), (0, False))
            # Reference rasterizer uses the same phase, without mirroring.
            x, _, p, n = cache.batch([1, 3])
            raw, _, mass, length = RasterCache.batch(cache, [1, 3])
            self.assertTrue(torch.equal(x[:1], mirror_lanes(raw[:1]) if flip else raw[:1]))
            self.assertTrue(torch.equal(x[1], validation[0][0]))
            self.assertTrue(torch.equal(p[1], validation[2][0]))
            self.assertTrue(torch.equal(p, mass) and torch.equal(n, length))
        self.assertEqual(seen, {(ms, flag) for ms in range(20) for flag in (True, False)})
        self.assertIn((True, True), other)
        cache.set_step(None)
        for v, ref in zip(cache.batch([1, 2, 3]), self.reference.batch([1, 2, 3]), strict=True):
            self.assertTrue(v is ref or torch.equal(v, ref))

    def test_backward_replay_slice_permutation_and_restart(self):
        cache = self.cache
        plan = [object() for _ in range(3)]
        captured = []

        def collect(*args):
            self.assertEqual(cache.step, 1774)
            captured.append(cache.batch([1, 2, 1]))
            retry = cache.batch([2, 1])
            for j in (0, 2, 3):
                self.assertTrue(torch.equal(captured[-1][j], retry[j][[1, 0, 1]]))
            return (1., 1.)

        for _ in range(2):
            with patch.object(aug.train, "train_step", collect):
                with aug.views(cache, plan, {"offset": 1772}):
                    aug.train.train_step(None, None, None, plan[2], "cpu", 0)
                    self.assertIsNone(cache.step)
        for j in (0, 2, 3):
            self.assertTrue(torch.equal(captured[0][j], captured[1][j]))

    def test_reset_on_exception(self):
        item = object()
        with patch.object(aug.train, "train_step", side_effect=RuntimeError("fixture")):
            with aug.views(self.cache, [item], {"offset": 0}):
                with self.assertRaisesRegex(RuntimeError, "fixture"):
                    aug.train.train_step(None, None, None, item, "cpu", 0)
                self.assertIsNone(self.cache.step)
