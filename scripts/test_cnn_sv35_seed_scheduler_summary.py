"""Numerical isolation and artifact integrity checks, with no training or GPU calls."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from dcr.cnn_history_eval import EvalSet
from scripts import cnn_sv35_seed_scheduler_summary as sc


def toy():
    rng = np.random.default_rng(71)
    n = 30
    scores = rng.normal(size=n)
    rows = pd.DataFrame(
        dict(
            split="val",
            player_id=np.repeat(np.arange(8), n),
            player_id_base=np.repeat(np.arange(4), 2 * n),
            beatmap_id=np.tile(np.arange(n), 8),
            loss=np.tile(scores, 8) + rng.normal(size=n * 8),
        )
    )
    cv = sc.cal.CalibrationCV.__new__(sc.cal.CalibrationCV)
    ds = cv.val = EvalSet(rows, "val")
    cv.family = np.repeat(np.arange(15), 2)
    cv.frames = np.tile([9000, 18000, 30000], 10)
    cv.masks = sc.study.duration_masks(ds, cv.frames)
    cv.folds = {"family": list(sc.cal.make_folds(ds, cv.family, "family"))}
    m = sc.cal.assign_folds(cv.family, sc.cal.SEED, n=3) == 0
    masks = (m, m[ds.ia] & m[ds.ib], ~(m[ds.ia] | m[ds.ib]))
    return cv, masks, scores


def fake_trace(arm, n, metrics):
    """Drive only the scheduler and compare its outputs to independent arithmetic."""
    opt = torch.optim.AdamW([dict(params=[torch.tensor(0.0)], lr=3e-4, base_lr=3e-4)])
    policy = sc.run.Policy(opt, arm, n)
    records = []
    rates = []
    for step in range(1, n + 1):
        rates.append(policy.apply(step))
        if step in sc.run.checks(n):
            val = metrics[len(records)]
            records.append(
                dict(
                    step=step,
                    rate=rates[-1],
                    next_rate=policy.observe(step, val),
                    beta=1.0,
                    nll=val,
                    raw=val + 0.001,
                )
            )
    return dict(records=records, mean_multiplier=sum(rates) / n), rates


class SchedulerSummaryTests(unittest.TestCase):
    def test_holdout_family_folds_and_weights(self):
        cv, masks, _ = toy()
        h = sc.holdout_cv(cv, masks)
        select, _, kept = masks
        np.testing.assert_array_equal(h.val.weight, cv.val.weight[kept])
        np.testing.assert_array_equal(h.val.y, cv.val.y[kept])
        np.testing.assert_array_equal(
            np.array(h.val.ids)[h.val.ia], np.array(cv.val.ids)[cv.val.ia[kept]]
        )
        self.assertFalse(set(h.family) & set(cv.family[select]))
        covered = []
        for _, fit, ev in h.folds["family"]:
            fit_family = set(h.family[np.r_[h.val.ia[fit], h.val.ib[fit]]])
            eval_family = set(h.family[np.r_[h.val.ia[ev], h.val.ib[ev]]])
            self.assertFalse(fit_family & eval_family)
            covered.extend(ev)
        np.testing.assert_array_equal(sorted(covered), np.arange(kept.sum()))
        self.assertEqual(len(h.folds["family"]), 15)
        self.assertEqual(len(cv.val.ids), 30)

    def test_monitor_contamination_has_no_effect(self):
        cv, masks, x = toy()
        select, _, held = masks
        raw = np.stack([x, x**3, x + np.cos(x)])
        before = sc.score(
            sc.holdout_cv(cv, masks), "cosine", raw[:, ~select], "holdout"
        )[1]
        cv.val.y[~held] = 1 - cv.val.y[~held]
        cv.val.weight[~held] = 1e12
        raw[:, select] = 1e10
        after = sc.score(
            sc.holdout_cv(cv, masks), "cosine", raw[:, ~select], "holdout"
        )[1]
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])

    def test_reject_bad_regions(self):
        cv, (m, watch, held), _ = toy()
        with self.assertRaises(ValueError):
            sc.holdout_cv(cv, (m, watch, ~watch))
        with self.assertRaises(ValueError):
            sc.holdout_cv(cv, (m.astype(int), watch, held))
        cv.val.split = "test"
        with self.assertRaises(ValueError):
            sc.holdout_cv(cv, (m, watch, held))

    def test_independent_schedule_replay(self):
        for arm in sc.ARMS:
            for n in (3554, 3547, 3544):
                trace, actual = fake_trace(arm, n, [0.51] * 20)
                reconstructed, info = sc.verify_trace(arm, n, trace)
                np.testing.assert_allclose(reconstructed, actual, atol=1e-12)
                self.assertAlmostEqual(info["last_rate"], 0.1)
                self.assertAlmostEqual(info["area"], sum(actual), places=8)
                if arm == "plateau":
                    self.assertEqual(info["plateau_reductions"], 4)
                    self.assertEqual(info["reduced_after_pct"], "20,35,50,65")
                else:
                    self.assertEqual(info["plateau_reductions"], 0)

    def test_threshold_and_final_observation(self):
        # Initial training loss improves through check 17, then stalls. Check 20
        # would trigger a decrease if the run had one more interval.
        losses = [0.55 - i * 0.001 for i in range(17)] + [0.534, 0.5339, 0.5338]
        trace, _ = fake_trace("plateau", 3554, losses)
        rates, info = sc.verify_trace("plateau", 3554, trace)
        self.assertAlmostEqual(rates[-1], 1.0)
        self.assertEqual(info["plateau_reductions"], 0)
        for name in ("step", "rate", "next_rate", "beta"):
            bad = copy.deepcopy(trace)
            bad["records"][8][name] = -1
            with self.assertRaises((ValueError, AssertionError)):
                sc.verify_trace("plateau", 3554, bad)
        trace["mean_multiplier"] += 0.05
        with self.assertRaises(AssertionError):
            sc.verify_trace("plateau", 3554, trace)

    def test_exact_monitor(self):
        cv, (_, watch, _), raw = toy()
        ds = cv.val
        a, b, y, w = [v[watch] for v in (ds.ia, ds.ib, ds.y, ds.weight)]
        beta = sc.run.fit_beta(raw, a, b, y, w)
        last = {
            "nll": np.average(ds.losses(raw, beta)[watch], weights=w),
            "raw": np.average(ds.losses(raw, 1.0)[watch], weights=w),
            "beta": beta,
        }
        delta = sc.monitor_check(ds, raw, watch, last)
        np.testing.assert_allclose(list(delta.values()), 0.0, atol=1e-12)
        with self.assertRaises(ValueError):
            sc.monitor_check(ds, raw, watch, dict(last, nll=last["nll"] + 0.01))

    def test_identical_endpoint_intervals(self):
        cv, masks, x = toy()
        raw = {(a, s): x + np.eye(len(x))[s] for s in sc.SEEDS for a in sc.ARMS}
        with patch.object(sc.study, "DRAWS", 30):
            frame, effects = sc.validation(cv, masks, raw)
        self.assertEqual(len(frame), 6)
        self.assertEqual(set(frame.split), set(sc.PARTS))
        self.assertTrue((frame.oof_gain > 0.0).all())
        for k in ("delta", "account_lo", "account_hi", "min", "max"):
            np.testing.assert_allclose(effects[k], 0.0, atol=1e-13)
        np.testing.assert_allclose(
            effects.query("metric=='oof'")[["seed_0", "seed_1", "seed_2"]], 0.0
        )

    def test_manifest_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            cfg = {"arm": "plateau"}
            row = dict(config=cfg, files={})
            for name in (
                "train_scores.csv",
                "val_scores.csv",
                "trace.json",
                "final.pt",
            ):
                (path / name).write_text(name)
                row["files"][name] = sc.digest(path / name)
            (path / "result.json").write_text(json.dumps(row))
            self.assertEqual(sc.verify_manifest(path, cfg), row)
            (path / "trace.json").write_text("other schedule")
            with self.assertRaises(ValueError):
                sc.verify_manifest(path, cfg)
            del row["files"]["trace.json"]
            (path / "result.json").write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                sc.verify_manifest(path, cfg)


if __name__ == "__main__":
    unittest.main()
