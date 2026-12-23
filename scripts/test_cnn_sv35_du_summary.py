"""Synthetic tests for seed matching, calibration, symmetry and readout exports."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit
import torch

from scripts import cnn_sv35_du_summary as du


def synthetic():
    rng = np.random.default_rng(8)
    n = 36
    a, b = np.triu_indices(n, 1)
    cv = SimpleNamespace(frames=np.tile([9500, 18000, 33000], n//3),
                         family=np.arange(n), fold_seed=14)
    x = rng.normal(size=n)
    d = x[b] - x[a]
    y = rng.binomial(1, expit(d))
    cv.val = SimpleNamespace(split="val", y=y, ids=list(range(n)), ia=a, ib=b,
                             weight=1.+b%4, account=a)
    cv.masks = du.study.duration_masks(cv.val, cv.frames)
    cv.folds = {"family": list(du.make_folds(cv.val, cv.family, "family", cv.fold_seed))}
    return cv, x, rng


class DurationUncertaintyTest(unittest.TestCase):
    def test_pair_scale_and_training_loss(self):
        cv, x, rng = synthetic()
        ds, u = cv.val, rng.normal(scale=.3, size=len(x))
        z = du.pair_logits(x, u, ds.ia, ds.ib)
        scale = np.sqrt(2/(np.exp(2*u[ds.ia])+np.exp(2*u[ds.ib])))
        d = x[ds.ib]-x[ds.ia]
        np.testing.assert_allclose(z, d*scale, atol=1e-13)
        np.testing.assert_array_equal(np.sign(z), np.sign(d))
        np.testing.assert_allclose(z, -du.pair_logits(x, u, ds.ib, ds.ia))
        np.testing.assert_allclose(du.pair_logits(x, np.zeros_like(x), ds.ia, ds.ib), d)
        result = du.train_loss((ds.ids, vars(ds), ds.weight), x, u)
        for key, logits in (("score", d), ("native", z)):
            expected = np.average(np.logaddexp(0, logits)-logits*ds.y, weights=ds.weight)
            self.assertAlmostEqual(result[key], expected)

    def test_positive_global_and_duration_scaling_hold_out_both_families(self):
        cv, x, _ = synthetic()
        ds = cv.val
        d = x[ds.ib] - x[ds.ia]
        z = du.calibrate(cv, d)
        scaled = du.calibrate(cv, du.pair_logits(x, np.full_like(x, .4), ds.ia, ds.ib))
        np.testing.assert_allclose(scaled, z, rtol=1e-9, atol=1e-12)
        features = du.length_features(cv)
        _, _, ev = cv.folds["family"][1]
        baseline = du.calibrate(cv, d, features)
        ds.y[ev] = 1-ds.y[ev]
        after = du.calibrate(cv, d, features)
        np.testing.assert_array_equal(baseline[ev], after[ev])
        np.testing.assert_array_equal(np.sign(after), np.sign(d))

    @patch.object(du.study, "DRAWS", 50)
    def test_same_seed_differences_and_distinct_ensemble_aggregation(self):
        cv, x, rng = synthetic()
        u = rng.normal(size=len(x))*.45
        control = {s: (x+rng.normal(scale=.15, size=len(x)), np.zeros_like(x))
                   for s in du.ext.SEEDS}
        raw = dict(HA=control, U={1: (control[1][0]+4, u)},
                   TU={s: (v[0], u*(s+1)/2) for s, v in control.items()})
        out = du.analyze(cv, raw)
        self.assertFalse(out["models"]["U"]["complete"])
        self.assertNotIn("logit_mean", out["models"]["U"])
        self.assertEqual(out["paired"]["U-HA"]["score"]["seeds"], [1])
        self.assertAlmostEqual(out["paired"]["U-HA"]["score"]["delta"], 0.)
        self.assertIn("native-length", out["paired"]["TU-HA"])
        self.assertEqual(out["within"]["TU"]["native-score"]["accuracy_delta"], 0.)
        self.assertEqual(out["within"]["HA"]["native-score"]["account95"], [0., 0.])
        self.assertEqual(out["within"]["HA"]["native_length-length"]["account95"], [0., 0.])
        model = out["models"]["TU"]
        for mode in ("native", "length"):
            delta = out["within"]["TU"][f"native_length-{mode}"]["delta"]
            self.assertAlmostEqual(delta, model["native_length"]["nll"]-model[mode]["nll"])
        self.assertAlmostEqual(model["native"]["nll"], np.mean(list(model["native"]["by_seed"].values())))
        self.assertLess(model["logit_mean"]["nll"], model["native"]["nll"])
        self.assertNotAlmostEqual(model["logit_mean"]["nll"], model["raw_mean"]["nll"])
        total = sum(row["share"]*model["native"]["duration"][k] for k, row in out["duration"].items())
        self.assertAlmostEqual(total, model["native"]["nll"])
        self.assertEqual(set(out["paired"]["TU-U"]["native"]["duration_leave_family"]), set(du.study.CELLS))

    def test_missing_or_spurious_export_fields(self):
        ids = [1, 2, 3]
        frames = np.array([8000, 13500, 28400])
        v = np.log(frames/100.)
        scaler = dict(mean=v.mean(), std=v.std(), charts=3)
        shift = .3*(v-v.mean())/v.std()
        table = pd.DataFrame(dict(beatmap_id=ids, n_frames=frames, score=[-.3, .5, .2],
                                  u=[.2, -.1, .0], time_shift=shift))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"val_scores.csv"
            table.iloc[::-1].to_csv(path, index=False)
            score, u = du.read_table(path, "TU", ids, frames, .3, scaler)
            np.testing.assert_array_equal(score, table.score)
            np.testing.assert_array_equal(u, table.u)
            with self.assertRaises(ValueError):
                du.read_table(path, "T", ids, frames, .3, scaler)
            with self.assertRaises(AssertionError):
                du.read_table(path, "TU", ids, frames, .32, scaler)
            with self.assertRaises(AssertionError):
                du.read_table(path, "TU", ids, frames+1, .3, scaler)

    def test_variant_identity_and_matched_continuation(self):
        control = dict(parameters=578274, script="old", plan="a", parent="p")
        scaler = dict(mean=4.8, std=.5, charts=2)
        baseline = {"od_slope": torch.zeros(())}
        model = dict(baseline, time_slope=torch.zeros(()))
        model.update({"u_head.weight": torch.zeros(1, 96), "u_head.bias": torch.zeros(1)})
        cfg = dict(control, variant="TU", intermediate=[], milestones={}, duration_scaler=scaler,
                   parameters=578372, objective="heteroscedastic_bt", runner="old",
                   script=du.ext.sha(du.p4.ROOT / "scripts/cnn_sv35_du_train.py"))
        du.verify_variant("TU", Path("."), cfg, model, control, baseline, scaler)
        with self.assertRaisesRegex(ValueError, "continuation"):
            du.verify_variant("TU", Path("."), dict(cfg, plan="b"), model, control, baseline, scaler)
        with self.assertRaisesRegex(ValueError, "readout"):
            du.verify_variant("U", Path("."), cfg, model, control, baseline, scaler)


if __name__ == "__main__":
    unittest.main()
