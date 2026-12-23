"""Independent checks on synthetic data with repeated chart pairs and ties."""

from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit

from scripts import cnn_sv35_seed_coverage as audit


def fixture():
    rng = np.random.default_rng(911)
    rows = []
    for period, k in enumerate((1, 2, 9, 3, 1)):
        for i in range(k):
            rows.append(
                (period, period // 2, i + 10 if k > 1 else period + 25, float(i % 3))
            )
    rng.shuffle(rows)
    return pd.DataFrame(
        rows, columns=["player_id", "player_id_base", "beatmap_id", "loss"]
    ).assign(split="train")


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.rows = fixture()
        self.data = audit.TrainingSet(self.rows)
        self.scores = np.linspace(-1.25, 1.25, len(self.data.chart_ids))

    def test_replay_preserves_reference_losses(self):
        plan = audit.p4.history.sample_plan(self.rows, 17, budget=300)
        stage = self.data.stage(list(self.data.trace(plan, 17)))
        direct = []
        for charts, i, j, y, w in plan:
            d = self.scores[np.searchsorted(self.data.chart_ids, charts)]
            z = d[j] - d[i]
            direct.append(np.dot(np.logaddexp(0, z) - y * z, w) / w.sum(dtype=float))
        nll, _ = stage.train.loss_gradient(self.scores)
        self.assertAlmostEqual(nll, np.mean(direct), places=8)
        self.assertEqual(stage.draws, 4 * len(plan))
        self.assertLess(len(stage.keys["record"]), stage.occurrences)
        with self.assertRaises(ValueError):
            list(self.data.trace(plan, 18))

    def test_denominators_and_pair_key(self):
        self.assertEqual(
            self.data.denom,
            dict(account=2, period=3, record=14, chart=9, pair=40, chart_pair=36),
        )
        idx = self.data.pair_key(self.data.right, self.data.left)
        np.testing.assert_array_equal(idx, np.arange(40))
        with self.assertRaises(ValueError):
            self.data.pair_key(np.array([0]), np.array([2]))

    def test_exposure_and_jaccard(self):
        plan = audit.p4.history.sample_plan(self.rows, 2, budget=25)
        stage = self.data.stage(list(self.data.trace(plan, 2)))
        tables = audit.coverage(self.data, {"total": {i: stage for i in range(3)}})
        self.assertTrue(all(x["jaccard"] == 1 for x in tables["overlaps"]))
        self.assertTrue(all(x["all_three"] == x["union"] for x in tables["unions"]))

    def test_different_accounts_and_canonical_direction(self):
        rows = fixture()
        rows.loc[rows.player_id == 2, "loss"] *= -1
        data = audit.TrainingSet(rows)
        # First two periods have the pair (10,11) in opposite directions.
        samples = {
            s: SimpleNamespace(keys={"pair": np.array([p])})
            for s, p in enumerate([0, 1])
        }
        row = audit.conflicts(data, "total", samples)[0]
        self.assertEqual((row["distinct_untied"], row["opposite"]), (1, 1))
        samples[1] = samples[0]
        self.assertEqual(
            audit.conflicts(data, "total", samples)[0]["distinct_untied"], 0
        )

    def test_exact_gradient_and_sampling_variance_by_enumeration(self):
        data = self.data
        # Each subset receives probability n / (N * C(n, k)).
        w, g, mean, period = [], [], [], []
        rec_hit = np.zeros(data.denom["record"])
        pair_hit = np.zeros(data.denom["pair"])
        for p, n in enumerate(data.sizes):
            subsets = list(combinations(np.flatnonzero(data.period == p), min(6, n)))
            subprob = n / len(data.chart) / len(subsets)
            local = []
            for subset in subsets:
                grad = np.zeros_like(self.scores)
                rec_hit[list(subset)] += subprob
                pairs = list(combinations(subset, 2))
                for left, right in pairs:
                    i, j = data.chart[left], data.chart[right]
                    target = (np.sign(data.loss[right] - data.loss[left]) + 1) / 2
                    v = (expit(self.scores[j] - self.scores[i]) - target) / len(pairs)
                    grad[i] -= v
                    grad[j] += v
                    pair_hit[data.pair_key(left, right)] += subprob
                w.append(subprob)
                g.append(grad)
                period.append(p)
                local.append(grad)
            mean.append(np.mean(local, axis=0))
        ref = np.average(g, axis=0, weights=w)
        _, obs = data.full.loss_gradient(self.scores)
        np.testing.assert_allclose(ref, obs, atol=1e-12)
        variance = audit.draw_variance(data, self.scores, obs)
        cond = np.array(mean)[period]
        self.assertAlmostEqual(
            variance["between"], np.average(((cond - ref) ** 2).sum(axis=1), weights=w)
        )
        self.assertAlmostEqual(
            variance["within"], np.average(((g - cond) ** 2).sum(axis=1), weights=w)
        )
        expected = data.expected(3)
        self.assertAlmostEqual(expected["record"], (1 - (1 - rec_hit) ** 3).mean())
        self.assertAlmostEqual(expected["pair"], (1 - (1 - pair_hit) ** 3).mean())
        self.assertAlmostEqual(
            expected["pair_mass"],
            np.average(1 - (1 - pair_hit) ** 3, weights=data.full.weight),
        )

    def test_own_vs_other(self):
        stages = {"total": {}}
        for i in audit.SEEDS:
            plan = audit.p4.history.sample_plan(self.rows, i, budget=90)
            stages["total"][i] = self.data.stage(list(self.data.trace(plan, i)))
        scores = {f"H60_{i}": self.scores for i in (*audit.SEEDS, "mean")}
        result = audit.gradient_checks(self.data, stages, scores)
        contrast = audit.schedule_contrast(result["scores"])[0]
        self.assertAlmostEqual(contrast["other_minus_own"], 0)
        self.assertAlmostEqual(contrast["seed_mean"], contrast["member_mean"])

    def test_validated_frozen_export(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(audit, "ROOT", Path(temp) / "seeds"),
            patch.object(audit.p4, "RUN_DIR", Path(temp)),
        ):
            for seed in audit.SEEDS:
                path = audit.ROOT / str(seed) / "baseline" / "train_scores.csv"
                ref = Path(temp) / "length" / str(seed) / "H60" / "final.pt"
                ref.parent.mkdir(parents=True)
                path.parent.mkdir(parents=True)
                ref.write_text(str(seed))
                frame = pd.DataFrame(dict(beatmap_id=self.data.all_charts, score=seed))
                frame.iloc[::-1].to_csv(path, index=False)
                cfg = dict(
                    arm="baseline",
                    seed=seed,
                    steps=0,
                    checkpoint=audit.digest(ref),
                    source=audit.p4.manifest()["plans"][str(seed)]["sha256"],
                )
                (path.parent / "result.json").write_text(
                    json.dumps(dict(config=cfg, files={path.name: audit.digest(path)}))
                )
            raw, hashes = audit.baseline_scores(self.data)
            self.assertEqual(len(hashes), 3)
            np.testing.assert_array_equal(raw["H60_mean"], np.ones_like(self.scores))
            path.write_text("modified")
            with self.assertRaisesRegex(ValueError, "Unmatched baseline"):
                audit.baseline_scores(self.data)


if __name__ == "__main__":
    unittest.main()
