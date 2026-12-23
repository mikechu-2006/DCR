"""Synthetic locality, split safety and raw-only intervention checks."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_dan_eval import target_set  # noqa: E402
from dcr.cnn_history import square_threshold  # noqa: E402
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from scripts import cnn_rf_diagnostics as rf  # noqa: E402


class FakeCache:
    def __init__(self):
        self.frames = {1: 12789, 2: 15121, 3: 12381, 4: 28091, 5: 79}

    def batch(self, ids):
        lengths = torch.tensor([self.frames[bid] for bid in ids])
        frames = (int(lengths.max()) + 19) // 20 * 20
        x = torch.zeros(len(ids), 20, frames)
        p = torch.zeros(len(ids), frames // 2)
        for i, bid in enumerate(ids):
            if bid == 4:
                raise AssertionError("Read outside validation")
            n = self.frames[bid]
            rng = torch.Generator().manual_seed(bid)
            x[i, :2, :n] = torch.randn((2, n), generator=rng)
            p[i, n // 4] = 1.
        return x, torch.zeros(len(ids)), p, lengths


class SimpleModel(nn.Module):
    """Separately measurable local and direct paths with known receptive fields."""

    def __init__(self, offset):
        super().__init__()
        self.offset = offset

    def forward(self, x, od, p, lengths, *, raw_override=None, return_details=False):
        assert return_details
        direct = x if raw_override is None else raw_override
        src = (torch.arange(x.shape[-1] // 2) * 2 + self.offset).clamp(0, x.shape[-1]-1)
        r = x[:, 0, ::2] + 3 * direct[:, 1, src]
        return square_threshold(r, p, delta=.16)[0], {"r": r}


class DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_permutations(self):
        f, center = 16140, 6300
        original = np.arange(f)
        for side in rf.SIDES:
            idx = rf.side_index(f, 456, center // 2, side)
            lag = (original - center) * (-1 if side == "past" else 1)
            np.testing.assert_array_equal(idx != original, (lag > 800) & (lag <= 3000))
            np.testing.assert_array_equal(np.sort(idx), original)
            np.testing.assert_array_equal(idx % 100, original % 100)
            np.testing.assert_array_equal(idx, rf.side_index(f, 456, center // 2, side))
        for n in (29, 3998, 16003):
            for phase in range(rf.PHASES):
                idx = rf.core_index(f, n, 456, phase)
                np.testing.assert_array_equal(np.sort(idx), original)
                np.testing.assert_array_equal(idx[n:], original[n:])
                for start in range(rf.CORE * phase, n, rf.CORE * rf.PHASES):
                    protected = slice(max(0, start-800), min(n, start+rf.CORE+800))
                    np.testing.assert_array_equal(idx[protected], original[protected])

    def test_gradient_bins(self):
        c = 6100
        grad = torch.zeros(1, 2, 12202)
        grad[0, 0, [c-6000, c-801, c-800, c-258, c, c+1, c+799, c+3000, c+3001]] = -2
        g = rf._gradient_rows(grad, [c//2], 6000)
        np.testing.assert_array_equal(g, [[2.]*9])
        self.assertAlmostEqual(sum(rf._gradient_summary([g])["mean_chart_fraction"].values()), 1.)
        with self.assertRaises(ValueError):
            rf._gradient_rows(grad, [c//2], 3000)

    def test_positions(self):
        cache, ids = FakeCache(), [1, 2, 3, 5]
        picks = rf.select_positions(cache, ids, 3)
        self.assertEqual(picks, rf.select_positions(cache, ids[::-1], 3))
        self.assertEqual(set(picks), {1, 2, 3})
        for arm, offset in [("S", 258), ("M", -800), ("R16", 569), ("R60", 1210)]:
            row = rf.positions(SimpleModel(offset), cache, ids, arm, torch.device("cpu"), 3)
            self.assertEqual(row["tokens_50hz"], picks)
            self.assertEqual(row["gradients"]["all"]["total_l1"]["mean"], 4)
            if arm.startswith("R"):
                self.assertEqual(row["gradients"]["cnn"]["total_l1"]["mean"], 1)
                self.assertEqual(row["gradients"]["raw"]["total_l1"]["mean"], 3)
            for shift in row["absolute_score_shift"].values():
                self.assertEqual(shift["past"]["maximum"], 0)
                self.assertEqual(shift["future"]["nonzero"], 3 if arm == "R60" else 0)

    def test_raw_validation(self):
        cache = FakeCache()
        val = EvalSet(pd.DataFrame(dict(player_id=1, player_id_base=1, split="val",
                                        beatmap_id=[1, 2, 3, 5], loss=np.log([.02, .03, .04, .05]))), "val")
        dan = target_set(val)
        for arm, offset in [("R16", 669), ("R60", 1888)]:
            result = rf.validation(SimpleModel(offset), cache, val, dan, arm, torch.device("cpu"))
            self.assertEqual(result["absolute_chart_shift"]["nonzero"], 0 if arm == "R16" else 3)
            for name in ("dan", "validation"):
                row = result[name]
                self.assertEqual(row["original"]["beta"], row["shuffled"]["beta"])
                if arm == "R16":
                    self.assertEqual(row["delta_nll"], 0)
        val.split = "test"
        with self.assertRaises(ValueError):
            rf.validation(SimpleModel(669), cache, val, dan, "R16", torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
