"""Checks for frozen probability mappings and both held-out populations."""
from copy import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit
import torch

from scripts import cnn_sv35_nocap_eval as ev
from scripts.test_cnn_sv35_du_summary import synthetic
from scripts.test_cnn_sv35_ha50_link import dataset


def members(values):
    return {**dict(zip(ev.SEEDS, values, strict=True)), "ensemble": np.mean(values, axis=0)}


class NoCapEvaluation(unittest.TestCase):
    def test_training_scores_match_float64_network(self):
        from scripts.cnn_sv35_nocap_train import link_logits

        diff = np.array([-21., -3., -.01, 0., .01, 3., 21.])
        for arm, link in (("B", [.4, .03]), ("R", [-.01, 0.]), ("C", [1.1, .05]), ("C", [.9, 0.])):
            expected = link_logits(torch.as_tensor(diff), arm, torch.tensor(link, dtype=torch.float64))[0]
            np.testing.assert_allclose(ev.native_logits(arm, diff, link), expected.numpy(), atol=1e-12)
        cv, d, rng = synthetic()
        ds = dataset(cv, "test")
        a = members([np.stack([d+rng.normal(size=len(d)), np.zeros_like(d)]) for _ in ev.SEEDS])
        for arm in ("A", "U", "Ud", "O"):
            r = ev.raw_metrics(ds, {arm: a}, {arm: {s: [] for s in ev.SEEDS}})[arm]
            expected = [ds.evaluate(dict(zip(ds.ids, a[s][0], strict=True)), beta=1.)["nll"] for s in ev.SEEDS]
            self.assertAlmostEqual(r["single"], np.mean(expected))

    def test_training_links_check_schedule(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"plans").mkdir()
            manifest = root/"manifest.json"
            info = dict(coverage=dict(train=dict(rows_sha256="train"), val=dict(charts=17)),
                        plans={s: dict(sha256=s) for s in ev.SEEDS})
            ev.write(manifest, info)
            api = SimpleNamespace(SPLIT_INFO=manifest, manifest=lambda: info)
            checksum = ev.ha.ext.sha(manifest)
            plan = dict(protocol=ev.PROTOCOL, manifest=checksum, train="train", plans={})
            for s in ev.SEEDS:
                plan["plans"][s] = dict(prefix=s, digest="schedule"+s, steps=[1, 3, 5], views=[100, 300, 500])
                folder = root/"R"/s
                folder.mkdir(parents=True)
                config = dict(objective="bounded_no_l2", ridge=0., stage="extension", schedule="schedule"+s,
                              manifest=checksum, train_rows="train", offset=3, steps=2, total_views=500,
                              mirror_prob=.5, phase_ms=20, end_lr=.01)
                ev.write(folder/"result.json", dict(config=config, link=[0., .1], val_exact=17))
            ev.write(root/"plans/plans.json", plan)
            self.assertEqual(ev.training_links(api, root, ["O", "R"])["R"]["0"], [0., .1])
            plan["plans"]["1"]["digest"] = "wrong"
            ev.write(root/"plans/plans.json", plan)
            with self.assertRaisesRegex(ValueError, "schedule"):
                ev.training_links(api, root, ["O", "R"])

    def test_sat_matches_previous_objective_and_cap_only_remains_bounded(self):
        cv, d, _ = synthetic()
        val = dataset(cv, "val")
        val.y[0] = .5
        x = d[val.ib] - d[val.ia]
        x.flags.writeable = False
        params = ev.fit_links(x, val.y, val.weight)
        old = ev.ha.calibrate(val, d)
        logits = ev.predict(x, params)
        for name, z in ev.ha.predict(x, old).items():
            np.testing.assert_allclose(logits[name], z, rtol=0, atol=1e-9)
        for link in ("sat", "sat0"):
            self.assertLessEqual(params[link]["limit"], 8.)
            self.assertGreaterEqual(params[link]["a"], .5)
            self.assertLessEqual(params[link]["a"], 2.)
            self.assertGreaterEqual(params[link]["c"], 0.)
            self.assertLessEqual(params[link]["c"], 1.)
        x_extreme = np.array([-1e9, -1., 0., 1., 1e9])
        for name, z in ev.predict(x_extreme, params).items():
            np.testing.assert_allclose(z, -z[::-1])
            np.testing.assert_array_equal(np.sign(z), np.sign(x_extreme))
            if name in ("sat", "sat0"):
                self.assertLessEqual(np.max(np.abs(z)), 8.)
        eps, k = params["noise"]["epsilon"], params["noise"]["k"]
        p = eps/2 + (1-eps)*expit(k*params["beta"]*x)
        np.testing.assert_allclose(expit(logits["noise"]), p)
        costs = ev.losses(x, val.y, params)
        np.testing.assert_allclose(costs["noise"], -val.y*np.log(p)-(1-val.y)*np.log1p(-p))
        self.assertLessEqual(val.weight @ costs["sat0"], val.weight @ costs["sat"] + 1.e-7)

    def test_single_member_loss_and_ensemble_inputs(self):
        cv, d, rng = synthetic()
        val = dataset(cv, "val")
        ds = dataset(cv, "test")
        ds.y = 1 - val.y
        ds.y[::40] = .5
        original = members([np.stack((d*3+rng.normal(size=len(d)), np.zeros_like(d))) for _ in ev.SEEDS])
        native = members([np.stack((d+rng.normal(size=len(d)), rng.normal(0, .2, len(d)))) for _ in ev.SEEDS])
        raw = {s: np.stack((v[0], np.zeros_like(v[1]))) for s, v in native.items()}
        scores = dict(O=original, U=native, Ud=raw)
        with self.assertRaises(ValueError):
            ev.calibrate(ds, scores)
        params = ev.calibrate(val, scores)
        with patch.object(ev, "fit_links", side_effect=AssertionError):
            out = ev.evaluate(ds, scores, params, cv.frames, cv.family, draws=30)
            with self.assertRaises(ValueError):
                ev.evaluate(val, scores, params, cv.frames, cv.family)
        json.dumps(out, allow_nan=False)
        single = out["single"]["all"]["metrics"]
        ens = out["ensemble"]["all"]["metrics"]
        for arm in scores:
            for metric in ev.METRICS:
                self.assertAlmostEqual(single[f"{arm}.{metric}"],
                                       np.mean([out["by_seed"][arm][s][metric] for s in ev.SEEDS]))
        self.assertNotAlmostEqual(ens["U.sat"], single["U.sat"])
        self.assertNotAlmostEqual(ens["U.bt"], ens["Ud.bt"])
        self.assertEqual(ens["U.acc"], ens["Ud.acc"])
        self.assertEqual(out["ensemble"]["all"]["contrasts"]["U.acc-Ud.acc"]["account95"], [0., 0.])
        self.assertEqual(out["ties"], int(np.sum(ds.y == .5)))
        gap = np.abs(ev.oriented(ds, original["ensemble"]))
        mask = gap >= 6.
        truth = np.where(ev.oriented(ds, native["ensemble"]) > 0., 1 - ds.y, ds.y)
        observed = np.average(truth[mask], weights=ds.weight[mask])
        self.assertAlmostEqual(out["reliability"]["6+"]["ensemble"]["U"]["observed"], observed)
        self.assertEqual(out["single"]["ge6"]["pairs"], int(mask.sum()))
        self.assertAlmostEqual(out["ensemble"]["lt3"]["share"]+out["ensemble"]["ge3"]["share"], 1.)

    def test_artifact_completeness_and_ids(self):
        cv, d, _ = synthetic()
        val = dataset(cv, "val")
        frames = dict(zip(val.ids, cv.frames, strict=True))
        cfg = dict(protocol=ev.PROTOCOL, variant="U", arm="H60", target=50, random_mirror=True,
                   jitter=True, power=2, scale=.4, od_input="head", sv=False)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for s in ev.SEEDS:
                folder = root / "U" / s
                folder.mkdir(parents=True)
                dest = folder / "val_scores.csv"
                pd.DataFrame(dict(beatmap_id=val.ids, n_frames=cv.frames,
                                  score=d+int(s), u=.2*int(s))).iloc[::-1].to_csv(dest, index=False)
                files = {"val_scores.csv": ev.ha.ext.sha(dest), "final.pt": "abc"}
                ev.write(folder/"result.json", dict(config=dict(cfg, seed=int(s)), files=files))
                if s != "2":
                    (folder/"test_scores.csv").touch()
            self.assertEqual(ev.available(root), ["O"])
            scores, _ = ev.load_scores(val, frames, ["U"], root)
            np.testing.assert_allclose(scores["U"]["ensemble"][0], d+1)
            np.testing.assert_allclose(scores["U"]["ensemble"][1], .2)
            np.testing.assert_array_equal(scores["Ud"]["ensemble"][1], 0.)
            duplicate_frames = copy(frames)
            duplicate_frames[val.ids[1]] += 1
            with self.assertRaises(AssertionError):
                ev.load_scores(val, duplicate_frames, ["U"], root)
            with (root/"U/1/val_scores.csv").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                ev.load_scores(val, frames, ["U"], root)

    def test_expected_contrasts(self):
        keys = {f"{a}-{b}" for a, b in ev.contrasts([*ev.ARMS, "Ud", "Vd"])}
        for key in ("A.bt-O.bt", "B.sat-A.sat", "B.sat-A.bt", "C.noise-B.sat", "U.noise-Ud.noise",
                    "R.sat0-B.sat", "R.sat0-R.sat", "R.bt-B.bt", "V.sat-B.sat", "V.sat-Vd.sat"):
            self.assertIn(key, keys)
        x = np.array([-3., 0., 12.])
        for name in ("V", "Vd"):
            np.testing.assert_array_equal(ev.native_logits(name, x, [.1, .02]),
                                          ev.native_logits("B", x, [.1, .02]))


if __name__ == "__main__":
    unittest.main()
