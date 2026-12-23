"""Checks for validation-only fitting and held-out loss accounting."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from dcr.cnn_history_eval import EvalSet
from scripts import cnn_sv35_ha50_link as model
from scripts.test_cnn_sv35_du_summary import synthetic


def dataset(cv, part):
    ds = EvalSet.__new__(EvalSet)
    ds.__dict__.update(vars(cv.val))
    ds.split = part
    ds.pos = {i: i for i in ds.ids}
    ds.coverage = dict(pairs=len(ds.y))
    return ds


class TestFrozenLink(unittest.TestCase):
    def test_cannot_fit_on_test(self):
        cv, raw, _ = synthetic()
        with self.assertRaises(ValueError):
            model.calibrate(dataset(cv, "test"), raw)
        with self.assertRaises(ValueError):
            model.calibrate(SimpleNamespace(split="train"), raw)

    def test_probability_and_loss(self):
        cv, raw, _ = synthetic()
        val = dataset(cv, "val")
        raw.flags.writeable = False
        params = model.calibrate(val, raw)
        diff = raw[val.ib]-raw[val.ia]
        a, b = model.link.fit(diff, val.y, val.weight, beta=params["beta"], penalty=.01)
        x = np.r_[-1.e9, diff, 0., 1.e9]
        z = model.predict(x, params)["sat"]
        np.testing.assert_allclose(z, model.link.saturate(x, a, b))
        np.testing.assert_array_equal(np.sign(z), np.sign(x))
        self.assertLessEqual(np.max(np.abs(z)), 8)
        np.testing.assert_allclose(expit(z)+expit(model.predict(-x, params)["sat"]), 1.)
        test = dataset(cv, "test")
        test.y = 1-val.y
        row = model.score(test, raw, params)
        p = expit(model.link.saturate(diff, a, b))
        np.testing.assert_allclose(row["sat"], -test.y*np.log(p)-(1-test.y)*np.log1p(-p))

    @patch.object(model.study, "DRAWS", 30)
    def test_no_refitting_and_contribution_accounting(self):
        cv, raw, rng = synthetic()
        val, test = dataset(cv, "val"), dataset(cv, "test")
        test.y = test.y.copy()
        test.y[0] = .5
        scores = {str(s): 3*raw+rng.normal(0, .1, len(raw)) for s in range(3)}
        scores["ensemble"] = np.mean(list(scores.values()), axis=0)
        params = {k: model.calibrate(val, x) for k, x in scores.items()}
        with patch.object(model.link, "fit", side_effect=AssertionError), \
                patch.object(model.du, "fit_slope", side_effect=AssertionError):
            result = model.evaluate(test, scores, params, cv.frames, cv.family)
        rows = result["results"]
        self.assertAlmostEqual(rows["single"]["sat"], np.mean([rows[str(i)]["sat"] for i in range(3)]))
        self.assertAlmostEqual(rows["ensemble"]["delta"], sum(x["contribution"] for x in result["bins"]))
        self.assertEqual(len(test.y), sum(result["tails"][k]["pairs"] for k in ("below3", "atleast3")))


if __name__ == "__main__":
    unittest.main()
