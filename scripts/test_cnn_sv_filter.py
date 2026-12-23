"""Synthetic checks for the SV development split. No player files needed."""

import unittest

import numpy as np
import pandas as pd
import torch

from scripts import cnn_sv_filter as sv
from scripts.cnn_sv_filter_features import measure
from scripts.cnn_sv_filter_replay import flat_input


class TestSVFilter(unittest.TestCase):
    def test_note_window_and_chord_mass(self):
        speed = np.zeros(240)
        speed[10:] = 0.25
        notes = np.zeros(240, int)
        notes[[9, 10, 109, 110]] = [1, 1, 2, 6]
        row = measure(speed, np.zeros_like(speed), notes)
        # Exactly three out of ten notes should be exposed and trigger the cut.
        self.assertEqual(row["exposure_1s"], 0.3)
        self.assertTrue(sv.candidates(pd.DataFrame([row]))["exposure_1s_0.3"][0])
        self.assertEqual(row["big_active"], 1)

    def test_redundant_markers_and_small_changes(self):
        speed = np.linspace(0, 0.5, 200)
        row = measure(speed, np.ones_like(speed), np.ones(200, int))
        self.assertEqual(row["pulses"], 200)
        self.assertEqual(row["exposure_1s"], 0)
        self.assertFalse(sv.candidates(pd.DataFrame([row]))["exposure_1s_0.3"][0])

    def test_no_notes_near_change(self):
        notes = np.zeros(301, int)
        notes[[0, 300]] = 1
        row = measure((np.arange(301) > 50).astype(float), np.zeros(301), notes)
        self.assertEqual(row["big_changes"], 1)
        self.assertEqual(row["exposure_1s"], 0)
        self.assertEqual(row["big_active"], 0)

    def test_flat_replay(self):
        original = torch.ones(2, 20, 10)
        original[:, 18] = 0
        original[1, 18, [2, 3, 9]] = 1
        copy = original.clone()
        flat = flat_input(original)
        torch.testing.assert_close(copy, original)
        torch.testing.assert_close(flat[:, :17], original[:, :17])
        torch.testing.assert_close(flat[:, 19], original[:, 19])
        self.assertEqual(flat[:, 17].count_nonzero(), 0)
        self.assertEqual(flat[:, 18].sum(), 1)
        self.assertEqual(flat[1, 18, 2], 1)
        torch.testing.assert_close(flat_input(flat), flat)

    def test_interleaved_player_segments(self):
        players = [1, 2, 1, 2, 1, 1, 3, 3]
        rows = pd.DataFrame(
            dict(
                player_id=players,
                player_id_base=players,
                beatmap_id=[20, 10, 30, 40, 10, 40, 20, 10],
                split="val",
                loss=np.log([0.01, 0.02, 0.06, 0.08, 0.01, 0.07, 0.05, 0.02]),
            )
        )
        ds = sv.EvalSet(rows, "val")
        info, segments, dan, _ = sv.comparisons(ds, pd.DataFrame(index=ds.ids), {})
        keep = np.array(ds.ids) != 20
        count, stats = sv.remaining(info, keep)
        weight = sv.reweight(ds, (keep, count), segments)
        self.assertEqual(stats["eligible"], 5)
        self.assertEqual(stats["pairs"], 4)
        np.testing.assert_array_equal(weight[weight > 0], [1.0, 1.0, 1.0, 2.0])
        self.assertEqual(weight[dan.mask].sum(), 4)


if __name__ == "__main__":
    unittest.main()
