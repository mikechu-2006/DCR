"""Checks for the matched V continuation comparison."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from dcr.cnn_history_eval import EvalSet
from scripts import cnn_sv35_nocap_budget_eval as budget
from scripts.test_cnn_sv35_du_summary import synthetic


class BudgetEvalTest(unittest.TestCase):
    def test_exact_thresholds_and_binary_filter(self):
        loss = np.log1p(-np.array([.995, .965, .94, .996, .999]))
        rows = pd.DataFrame(dict(beatmap_id=np.arange(5), player_id=1, player_id_base=1,
                                 loss=loss, split="test"))
        ds = EvalSet(rows, "test")
        baseline = np.array([0., .9, 6., 1., 8.])
        groups = budget.masks(ds, baseline, False)
        for key, n in (("old", 3), ("one_high", 6), ("two_high", 1), ("old_near", 1), ("old_ge6", 1)):
            self.assertEqual(groups[key].sum(), n)
        self.assertFalse(groups["lt1"][1])
        keep = (ds.ia == 2) | (ds.ib == 2)
        for k in ("ia", "ib", "y", "weight", "account"):
            setattr(ds, k, getattr(ds, k)[keep])
        subset = budget.masks(ds, baseline, True)
        self.assertNotIn("two_high", subset)
        np.testing.assert_array_equal(subset["one_high"], groups["one_high"][keep])
        self.assertEqual(subset["old"].sum(), 2)
        ds.y[0] = 1-ds.y[0]
        with self.assertRaises(AssertionError):
            budget.masks(ds, baseline, True)

    def test_fold_exclusion_and_frozen_test(self):
        cv, d, rng = synthetic()
        ds, family = cv.val, cv.family//2
        outputs = {"Vd": np.stack([d, np.zeros_like(d)]),
                   "V": np.stack([d, rng.normal(scale=.2, size=len(d))])}
        values, params, folds = budget.validate(ds, family, outputs)
        np.testing.assert_array_equal(values["Vd.acc"], values["V.acc"])
        self.assertNotAlmostEqual(params["V"]["beta"], params["Vd"]["beta"])
        name, _, held = budget.cv.family_folds(ds, family)[1]
        touched = np.unique(family[np.r_[ds.ia[held], ds.ib[held]]])
        ds.y[np.isin(family[ds.ia], touched) | np.isin(family[ds.ib], touched)] = .5
        _, _, after = budget.validate(ds, family, outputs)
        self.assertEqual(folds["V"][name], after["V"][name])
        ds.split = "test"
        with self.assertRaises(ValueError):
            budget.fit(ds, d[ds.ib]-d[ds.ia], slice(None))
        files = {"V": dict(metadata="meta", model="checkpoint")}
        frozen = dict(files=files, parameters=params)
        with patch.object(budget, "fit", side_effect=AssertionError("test fitting")):
            test = budget.heldout(ds, outputs, files, frozen)
        z = budget.ev.oriented(ds, outputs["V"])*params["V"]["beta"]
        np.testing.assert_allclose(test["V.bt"], np.logaddexp(0., z)-ds.y*z)
        with self.assertRaises(ValueError):
            budget.heldout(ds, outputs, {"V": dict(metadata="meta", model="changed")}, frozen)

    def test_all_contrasts_are_paired_and_sensitive_to_families(self):
        cv, _, rng = synthetic()
        ds = cv.val
        names = ["O", "Vd", "V", "Nd", "N", "Ld", "L", "Fd", "F", "Pd", "P"]
        data = {f"{a}.{k}": rng.normal(size=len(ds.y)) for a in names for k in budget.METRICS}
        data["P.acc"] = data["Pd.acc"]
        keep = {"all": np.ones(len(ds.y), bool)}
        groups = budget.summarize(ds, cv.family, keep, data, 100)
        contrasts = groups["all"]["contrasts"]
        self.assertEqual(len(contrasts), 55*3+11)
        self.assertEqual(contrasts["P.acc-Pd.acc"]["account95"], [0., 0.])
        for other in ("O", "V", "N", "L", "F"):
            diff = data["P.sat"]-data[other+".sat"]
            result = contrasts["P.sat-"+other+".sat"]
            self.assertAlmostEqual(result["delta"], np.average(diff, weights=ds.weight))
            loo = result["leave_family"]
            kept = (ds.ia != loo["min_without"]) & (ds.ib != loo["min_without"])
            self.assertAlmostEqual(loo["min"], np.average(diff[kept], weights=ds.weight[kept]))
        json.dumps(groups, allow_nan=False)

    def test_parent_draws_and_split_integrity(self):
        self.assertEqual(budget.arm_names(["N", "L", "F", "P"]), ["O", "V", "N", "L", "F", "P"])
        for extra in (["V"], ["Vd"], ["P", "P"], ["K", "Kd"], ["../alias"]):
            with self.assertRaises(ValueError):
                budget.arm_names(extra)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "budget/N/0"
            folder.mkdir(parents=True)
            plans = folder.parents[1] / "plans"
            plans.mkdir()
            path = plans / "N.npz"
            path.write_bytes(b"draws")
            plan = dict(drawn=50, retained=47, steps=1, digest="new", sha256=budget.sha(path))
            meta = dict(protocol=budget.p4.PROTOCOL, seed=0, prefix_digest="start", prefix=dict(drawn=100),
                        parent_state="init", start=2, parent="checkpoint", plans={"N": plan})
            (plans/"budget.json").write_text(json.dumps(meta))
            spec = budget.budget_endpoint(folder, "N", "checkpoint")
            self.assertEqual(spec["total_views"], 150)
            self.assertEqual(spec["retained"], 147)
            cfg = dict(protocol=budget.p4.PROTOCOL, manifest=budget.sha(budget.p4.SPLIT_INFO),
                       seed=0, variant="V", arm="H60", objective="heteroscedastic_bounded", ridge=.01,
                       power=2, scale=.4, sv=False, od_input="head", random_mirror=True,
                       jitter=True, mirror_prob=.5, phase_ms=20, **spec)
            (folder/"val_scores.csv").write_text("beatmap_id,score,u,n_frames\n4,1,.2,12\n2,3,.3,14\n")
            for name in ("final.pt", "train_scores.csv"):
                (folder/name).write_text(name)
            hashes = {p.name: budget.sha(p) for p in folder.iterdir()}
            (folder/"result.json").write_text(json.dumps(dict(config=cfg, files=hashes)))
            args = folder, SimpleNamespace(split="val", ids=[2, 4]), {2: 14, 4: 12}, "N"
            output, _ = budget.read_v(*args, "checkpoint")
            np.testing.assert_array_equal(output, [[3., 1.], [.3, .2]])
            with self.assertRaisesRegex(ValueError, "parent"):
                budget.read_v(*args, "other")
            (folder/"val_scores.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                budget.read_v(*args, "checkpoint")
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "training plan"):
                budget.read_v(*args, "checkpoint")


if __name__ == "__main__":
    unittest.main()
