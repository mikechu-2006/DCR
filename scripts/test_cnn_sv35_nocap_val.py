"""Synthetic leakage, direction, completeness and paired metric checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import cnn_sv35_nocap_val as val
from scripts.test_cnn_sv35_du_summary import synthetic


class NoCapValidationTest(unittest.TestCase):
    def test_both_chart_families_excluded_and_outcome_held_out(self):
        cv, d, _ = synthetic()
        ds = cv.val
        family = cv.family//2
        folds = val.family_folds(ds, family)
        self.assertEqual(len(folds), 15)
        name, train, held = folds[1]
        held_families = np.unique(family[np.r_[ds.ia[held], ds.ib[held]]])
        touched = np.isin(family[ds.ia], held_families) | np.isin(family[ds.ib], held_families)
        self.assertFalse(touched[train].any())
        out = np.stack((d, np.zeros_like(d)))
        _, before = val.crossfit(ds, folds, out, mixture=True)
        ds.y[touched] = .5
        _, after = val.crossfit(ds, folds, out, mixture=True)
        self.assertEqual(before[name], after[name])
        with self.assertRaises(ValueError):
            val.crossfit(ds, folds[:-1], out, mixture=False)
        with self.assertRaises(ValueError):
            val.crossfit(ds, [*folds, folds[0]], out, mixture=False)
        ds.split = "test"
        with self.assertRaises(ValueError):
            val.family_folds(ds, family)
        with self.assertRaises(ValueError):
            val.crossfit(ds, folds, out, mixture=False)

    def test_probability_links_match_previous_implementation(self):
        cv, d, _ = synthetic()
        ds = cv.val
        ds.y[::35] = .5
        d[1] = d[0]
        scores = np.stack((d, np.zeros_like(d)))
        d.flags.writeable = False
        losses, _ = val.crossfit(ds, cv.folds["family"], scores, mixture=True)
        old, _ = val.mix.compare(cv, d)
        for k, reference in old.items():
            np.testing.assert_allclose(losses[k], reference, atol=1e-8)
        self.assertIn("sat0", losses)
        diff = d[ds.ib] - d[ds.ia]
        np.testing.assert_array_equal(losses["acc"], (1+np.sign(diff))/2 == ds.y)

    @patch.object(val.study, "DRAWS", 50)
    def test_seed_means_fixed_bins_and_native_scale(self):
        cv, d, rng = synthetic()
        ds = cv.val
        folds = val.family_folds(ds, cv.family)
        members = {s: np.stack((d+rng.normal(scale=.2, size=len(d)), rng.normal(scale=.2, size=len(d))))
                   for s in val.SEEDS}
        members["ensemble"] = np.mean(list(members.values()), axis=0)
        raw = {s: np.stack((score, np.zeros_like(u))) for s, (score, u) in members.items()}
        masks = val.group_masks(ds, d, cv.frames)
        with self.assertRaises(ValueError):
            val.evaluate_arm(ds, folds, masks, {"0": members["0"]})
        native, scores, params = val.evaluate_arm(ds, folds, masks, members)
        plain, _, _ = val.evaluate_arm(ds, folds, masks, raw)
        self.assertNotIn("mix", scores["single"]["all"])
        self.assertIn("mix", scores["ensemble"]["all"])
        contrasts = val.paired(ds, cv.family, masks, {"U": native, "Ud": plain}, "ensemble")
        for key in contrasts:
            self.assertEqual(contrasts[key]["U.acc-Ud.acc"]["account95"], [0., 0.])
        json.dumps(contrasts, allow_nan=False)
        for metric in val.links.METRICS:
            self.assertAlmostEqual(scores["single"]["all"][metric],
                                   np.mean([scores[s]["all"][metric] for s in val.SEEDS]))
        small = np.abs(d[ds.ib]-d[ds.ia]) < 1
        self.assertAlmostEqual(scores["ensemble"]["lt1"]["acc"],
                               np.average(native["ensemble"]["acc"][small], weights=ds.weight[small]))
        self.assertNotAlmostEqual(scores["single"]["all"]["bt"], scores["ensemble"]["all"]["bt"])
        self.assertNotAlmostEqual(contrasts["all"]["U.bt-Ud.bt"]["delta"], 0.)
        errors = val.reliability(ds, folds, params["ensemble"], members["ensemble"], d)
        self.assertAlmostEqual(errors["0-1"]["observed"], 1-scores["ensemble"]["lt1"]["acc"])
        self.assertTrue(all(0 < errors["0-1"][k] <= .5 for k in (*val.links.LINKS, "mix")))

    def test_completeness_of_validation_endpoints(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for s in val.SEEDS:
                dest = root/"B"/s
                dest.mkdir(parents=True)
                (dest/"val_scores.csv").touch()
                if s != "0":
                    (dest/"result.json").touch()
            arms, missing = val.complete_arms(root)
            self.assertEqual(arms, ["O"])
            self.assertEqual(missing["B"], ["0"])
            (root/"B/0/result.json").touch()
            self.assertEqual(val.complete_arms(root)[0], ["O", "B"])


if __name__ == "__main__":
    unittest.main()
