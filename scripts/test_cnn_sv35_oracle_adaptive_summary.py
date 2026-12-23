"""Prevent validation loss or unequal budgets from affecting the endpoint choices."""
import unittest

import pandas as pd

from scripts import cnn_sv35_oracle_adaptive_summary as compare


class EndpointChoiceTest(unittest.TestCase):
    @staticmethod
    def data():
        return pd.DataFrame(
            [
                ("bt", 100033, 0.52, 0.51, 0.525),
                ("bt", 300016, 0.51, 0.52, 0.495),
                ("bt", 600030, 0.505, 0.514, 0.514),
                ("soft", 100033, 0.51, 0.50, 0.510),
                ("soft", 300016, 0.49, 0.51, 0.503),
                ("soft", 600030, 0.48, 0.52, 0.505),
                ("soft", 660005, 0.478, 0.53, 0.515),
            ],
            columns=["arm", "pairs", "train", "oof", "monitor"],
        )

    def test_monitor_separate_from_full_and_from_train(self):
        picked = compare.choices(self.data(), {"bt": True, "soft": True})
        self.assertEqual(picked["bt_lowest_train"], 2)
        self.assertEqual(picked["bt_monitor_chosen"], 1)
        self.assertEqual(picked["bt_lowest_val_descriptive"], 0)
        self.assertEqual(picked["soft_adaptive30"], 4)
        self.assertEqual(picked["soft_monitor_chosen"], 4)
        self.assertEqual(picked["soft_lowest_val_descriptive"], 3)

    def test_common_horizon_and_completion(self):
        frame = self.data()
        picked = compare.choices(frame, {"bt": True, "soft": False})
        self.assertEqual(picked["soft_latest"], 6)
        self.assertNotIn("soft_last", picked)
        self.assertEqual(picked["bt_last"], 2)
        self.assertEqual(picked["soft_same_budget"], 5)
        self.assertEqual(picked["bt_same_budget"], 2)


if __name__ == "__main__":
    unittest.main()
