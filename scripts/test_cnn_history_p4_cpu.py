"""Synthetic CPU regression checks for the 5 Hz P4 pilot."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from scripts.cnn_history_p4_scale import GRID, account_cv, coverage  # noqa: E402
from scripts.cnn_history_p4_cpu import Binned, Compact, DEVICE, MAX_BINS, POOLS, train  # noqa: E402
from scripts.cnn_history_pool_train import aggregate  # noqa: E402


class ToyCache:
    frames = {11: 79, 22: 141}
    notes = {11: 2, 22: 3}

    def batch(self, ids):
        n = ((max(self.frames[i] for i in ids) + 19) // 20) * 20
        h = torch.zeros(len(ids), 12, n)
        p = torch.zeros(len(ids), n//2)
        for j, bid in enumerate(ids):
            h[j, 0, 19] = 1
            h[j, 1, 19:29] = 1
            h[j, 2, 29] = 1
            h[j, 3, 20] = 1
            p[j, 9:11] = 1
            if bid == 22:
                h[j, 6, 140] = 1
                p[j, 70] = 1
        return None, h, p, torch.tensor([self.frames[i] for i in ids])


class PilotTests(unittest.TestCase):
    def setUp(self):
        guard = torch.random.fork_rng(devices=[])
        guard.__enter__()
        self.addCleanup(guard.__exit__, None, None, None)
        torch.manual_seed(0)
        self.base = Compact()

    def test_bins_and_partial_tail(self):
        cache = Binned(ToyCache(), [11, 22])
        x, _, p, lengths = cache.batch([11, 22])
        self.assertEqual(lengths.tolist(), [4, 8])
        torch.testing.assert_close(x[0, :4, :2], torch.tensor(
            [[1., 0.], [.05, .45], [0., 1.], [0., 1.]]))
        self.assertEqual(x[1, 6, 7].item(), 1.)
        self.assertEqual(p[1, 7].item(), 1.)
        self.assertEqual(p.sum(1).tolist(), [2., 3.])
        self.assertFalse(x[0, :, 4:].any())
        self.assertFalse(p[0, 4:].any())

    def test_five_second_receptive_field(self):
        x = torch.randn(2, 12, 64, requires_grad=True)
        d = self.base.local(x, torch.tensor([64, 64]))
        grad, = torch.autograd.grad(d[0, 31], x)
        active = grad[0].abs().sum(0).nonzero().flatten()
        self.assertEqual(active.tolist(), list(range(31-12, 31+13)))
        self.assertFalse(grad[1].any())

    def test_padding_scores_and_gradients(self):
        # Invalid positions contain nonzero noise to catch leakage between layers.
        x = torch.randn(3, 12, 48, requires_grad=True)
        lengths = torch.tensor([5, 27, 48])
        valid = torch.arange(48)[None] < lengths[:, None]
        p = torch.randint(1, 4, valid.shape).float() * valid
        d = self.base.local(x, lengths)
        self.assertFalse(d[~valid].any())
        for i, n in enumerate(lengths.tolist()):
            cropped = self.base.local(x[i:i+1, :, :n], lengths[i:i+1])
            torch.testing.assert_close(d[i, :n], cropped[0])
        for pool in POOLS:
            with self.subTest(pool=pool):
                self.base.pool = pool
                scores = self.base(x, None, p, lengths)
                separate = torch.cat([self.base(x[i:i+1, :, :n], None, p[i:i+1, :n], lengths[i:i+1])
                                      for i, n in enumerate(lengths.tolist())])
                torch.testing.assert_close(scores, separate)
                grad, = torch.autograd.grad(scores.sum(), x)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertFalse((grad * (~valid[:, None])).any())

    def test_receptive_fields_union_with_clipping_and_padding(self):
        x = np.ones(65)
        p = np.zeros(65)
        p[[0, 5, 64]] = 1
        result = coverage(x, p, {k: 0 for k in GRID})
        for stats in result.values():
            self.assertAlmostEqual(stats["effective"], 3)
            self.assertEqual(stats["top90"], 3)
            self.assertAlmostEqual(stats["top90_field"], (18+13)/65)

    def test_held_account_labels_do_not_select_scale_or_threshold(self):
        rng = np.random.default_rng(44)
        rows = pd.DataFrame([
            (account, 2*account+period, chart, rng.normal(), "val")
            for account in range(15) for period in range(2) for chart in range(4)
        ], columns=["player_id_base", "player_id", "beatmap_id", "loss", "split"])
        val = EvalSet(rows, "val")
        tables = [pd.DataFrame({k: rng.normal(size=4) for k in (*GRID, "mean")})]
        short = val.ia == 0
        out = account_cv(val, tables, short)
        self.assertEqual(sum(f["pairs"] for f in out["folds"]), len(val.y))
        held = (np.random.default_rng(out["seed"]).permutation(15) % 5)[val.account] == 0
        val.y[held] = 1 - val.y[held]
        swapped = account_cv(val, tables, short)
        self.assertEqual(out["folds"][0], swapped["folds"][0])
        self.assertNotEqual(out["folds"][1]["beta"], swapped["folds"][1]["beta"])
        with self.assertRaises(ValueError):
            account_cv(EvalSet(rows.assign(split="test"), "test"), tables, short)

    def test_train_and_readout_agree(self):
        cache = Binned(ToyCache(), [11, 22])
        pair = ([11, 22], np.array([0]), np.array([1]), np.ones(1, np.float32),
                np.ones(1, np.float32))
        x, _, p, lengths = cache.batch(pair[0])
        for pool in POOLS:
            with self.subTest(pool=pool):
                model = copy.deepcopy(self.base)
                model.pool = pool
                optimizer = train.optimizer_for(model, "warm")
                loss, norm = train.train_step(model, optimizer, cache, pair, DEVICE, MAX_BINS)
                self.assertTrue(np.isfinite(loss))
                self.assertGreater(norm, 0.)
                self.assertFalse(torch.equal(model.head.weight, self.base.head.weight))
                with torch.no_grad():
                    score = train.forward(model.eval(), cache, pair[0], DEVICE)
                    swapped = aggregate(model.local(x, lengths), p, pool)
                    torch.testing.assert_close(score, swapped)


if __name__ == "__main__":
    unittest.main()
