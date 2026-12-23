"""Small, data-free checks for fixed-size multiscale mixtures."""

from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import cnn_sv35_multiscale as ms


class MultiscaleTests(unittest.TestCase):
    def test_balanced_permutations(self):
        groups = ms.assignments(("S", "M", "L"))
        self.assertEqual(len(groups), 6)
        self.assertEqual(groups["S0+M1+L2"], (("S", 0), ("M", 1), ("L", 2)))
        count = Counter()
        for values in groups.values():
            self.assertEqual(sorted(seed for _, seed in values), [0, 1, 2])
            count.update(values)
        self.assertEqual(count, {(a, s): 2 for a in "SML" for s in ms.SEEDS})
        self.assertEqual(len(ms.assignments(("S",) * 3)), 1)
        pairs = ms.assignments(("L", "H60", "H60"))
        self.assertEqual(len(pairs), 3)
        self.assertEqual({t[0][1] for t in pairs.values()}, {0, 1, 2})
        self.assertTrue(all(t[1][1] < t[2][1] for t in pairs.values()))
        with self.assertRaises(ValueError):
            ms.assignments(("S", "M"))

    def test_averages_and_controls(self):
        # A deterministic nonlinear calibration makes the two pooling orders distinct.
        ds = SimpleNamespace(
            split="val",
            ia=np.array([0, 2]),
            ib=np.array([1, 3]),
            y=np.array([1.0, 0.0]),
            weight=np.array([1.0, 3.0]),
            account=np.array([0, 1]),
        )

        def fit(x, by, include_length):
            self.assertEqual(by, "family")
            self.assertFalse(include_length)
            return {"global_beta": 1 + x[0] ** 2}

        cv = SimpleNamespace(
            val=ds, crossfit=fit, family=np.arange(4), masks={"all": np.ones(2, bool)}
        )
        recipes = {k: (k,) * 3 for k in ("S", "M", "L", "H60")}
        rng = np.random.default_rng(17)
        raw = {(arm, seed): rng.normal(size=4) for arm in recipes for seed in ms.SEEDS}
        recipes["SML"] = ("S", "M", "L")
        rows, groups = ms.predictions(cv, raw, recipes)
        tag = "S0+M1+L2"
        members = [raw[key] for key in groups["SML"][tag]]

        def z(x):
            return np.diff(x)[::2] * (1 + x[0] ** 2)

        def loss(x):
            return np.logaddexp(0, (1 - 2 * ds.y) * x)

        raw_loss = loss(z(np.mean(members, axis=0)))
        logit_loss = loss(np.mean([z(x) for x in members], axis=0))
        self.assertFalse(np.allclose(raw_loss, logit_loss))
        np.testing.assert_allclose(rows["raw_mean"][tag][0], raw_loss)
        np.testing.assert_allclose(rows["logit_mean"][tag][0], logit_loss)
        for points in rows.values():
            np.testing.assert_allclose(
                points["SML"], np.mean([points[t] for t in groups["SML"]], axis=0)
            )
            np.testing.assert_allclose(
                points["SML_same"], np.mean([points[k] for k in "SML"], axis=0)
            )
        with patch.object(ms.study, "CELLS", ()), patch.object(ms.study, "DRAWS", 50):
            report = ms.summarize(
                cv, rows["raw_mean"], groups, ms.contrasts(recipes, groups)
            )["all"]
        m = report["estimates"]
        losses = [m[t]["nll"] for t in groups["SML"]]
        self.assertEqual(m["SML"]["nll_range"], [min(losses), max(losses)])
        self.assertAlmostEqual(m[tag]["nll"], (raw_loss[0] + 3 * raw_loss[1]) / 4)
        self.assertAlmostEqual(
            report["contrasts"]["SML-H60"]["nll"]["delta"],
            np.mean(losses) - m["H60"]["nll"],
        )
        ds.split = "train"
        with self.assertRaises(ValueError):
            ms.logits(cv, members[0])


if __name__ == "__main__":
    unittest.main()
