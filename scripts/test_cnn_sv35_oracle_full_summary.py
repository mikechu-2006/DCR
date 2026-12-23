"""Fixed-budget pairing, cross-fitted ensembles and clustered sensitivity."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import cnn_sv35_oracle_full_summary as report


class FullOracleTests(unittest.TestCase):
    def test_plan_must_match_before_relabeling(self):
        digest = report.job.train.plan_digest
        plan = [([2, 3], np.array([1.0])), ([3, 5], np.array([1.0, 0.0]))]
        ctx = (None, None, None, plan, dict(seed=0))
        base = dict(steps=2, views=3, schedule_sha256=digest(plan))
        cfg = dict(
            seed=0,
            stage="full",
            objective="soft",
            teacher="teacher",
            steps=1,
            pairs=2,
            total_steps=2,
            total_pairs=3,
            schedule=digest(plan),
            plan=digest(plan[1:]),
        )
        changed = [([3, 5], np.array([0.0, 1.0]))]
        with patch.object(
            report.job.base, "schedules", return_value={0: ((1, 1), (2, 3))}
        ):
            self.assertEqual(report.check_plan(ctx, cfg, plan[1:], base), plan[:1])
            for edit, tail in [
                (dict(plan=digest(changed)), changed),
                (dict(pairs=1), plan[1:]),
                (dict(objective="bt"), plan[1:]),
                (dict(seed=1), plan[1:]),
            ]:
                with self.assertRaises(ValueError):
                    report.check_plan(ctx, {**cfg, **edit}, tail, base)

    def test_validation_only(self):
        with self.assertRaises(ValueError):
            report.summarize(
                SimpleNamespace(val=SimpleNamespace(split="other")), None, None, None
            )

    def test_equal_seed_weight_and_descriptive_ensemble(self):
        left = np.arange(6)
        right = np.roll(left, -1)
        y = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
        w = np.arange(2.0, 14.0, 2.0)
        full = report.ctrl.coverage.Comparisons(left, right, y, w)
        ds = SimpleNamespace(
            ia=left, ib=right, y=y, weight=w, split="val", account=left // 2
        )

        def loss(z):
            return np.logaddexp(0, z) - y * z

        def calibrated(v):
            return (v[right] - v[left]) / (1 + np.abs(v[0]))

        def crossfit(v, include_length):
            self.assertFalse(include_length)
            return dict(
                global_beta=np.full(6, 1 / (1 + abs(v[0]))),
                global_loss=loss(calibrated(v)),
            )

        family = np.array([0, 0, 1, 2, 2, 3])
        cv = SimpleNamespace(val=ds, family=family, crossfit=crossfit)
        teacher, core = np.zeros(6), np.ones(6, dtype=bool)
        q, residual, _ = report.comp.teacher_targets(full, teacher, core)
        inputs = teacher, core, q, residual, report.comp.endpoint_mass(full, 1.0, 6)
        scores, logits = {}, {}
        rng = np.random.default_rng(42)
        for model in report.MODELS:
            n = 1 if model == "soft_warm" else 3
            for seed in report.SEEDS:
                x, v = rng.normal(size=(2, 6))
                stats = dict(all_train=full.loss_gradient(x)[0], sampled=0.6)
                scores[model, seed] = x, v, dict(steps=n, pairs=100 * n), stats
            logits[model] = np.stack(
                [calibrated(scores[model, s][1]) for s in report.SEEDS]
            )
        with patch.object(report.comp.study, "DRAWS", 40):
            tables = report.summarize(cv, SimpleNamespace(full=full), scores, inputs)
        by_seed = loss(logits["soft_full"]) - loss(logits["bt_full"])
        effect = tables["contrasts"].set_index("metric").loc["oof"]
        np.testing.assert_allclose(
            tables["seed_deltas"].oof, np.average(by_seed, axis=1, weights=w)
        )
        self.assertAlmostEqual(effect.delta, np.average(by_seed.mean(0), weights=w))
        self.assertLessEqual(effect.account_lo, effect.account_hi)
        kept = [(family[left] != i) & (family[right] != i) for i in np.unique(family)]
        d = [np.average(by_seed.mean(0)[mask], weights=w[mask]) for mask in kept]
        np.testing.assert_allclose([effect["min"], effect["max"]], [min(d), max(d)])
        self.assertEqual(set(tables["contrasts"].model), {"soft_full"})
        split = tables["descriptive_split"]
        self.assertEqual(len(split), 6)
        ensemble = np.average(loss(logits["soft_warm"].mean(0)), weights=w)
        train = np.mean([scores["soft_warm", s][0] for s in report.SEEDS], axis=0)
        np.testing.assert_allclose(split.ensemble_train, full.loss_gradient(train)[0])
        np.testing.assert_allclose(split.ensemble_oof, ensemble)
        np.testing.assert_allclose(
            split.single_minus_ensemble_oof, split.oof - ensemble
        )
        np.testing.assert_array_equal(split.ensemble_pairs, 300)


if __name__ == "__main__":
    unittest.main()
