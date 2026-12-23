"""Regression tests for balanced H60 schedules on synthetic player periods."""

import unittest

import numpy as np

from scripts import cnn_sv35_seed_sampling as sampler
from scripts import cnn_sv35_seed_sampling_audit as audit
from scripts.test_cnn_sv35_seed_coverage import fixture


class Offset:
    def __init__(self, offset):
        self.offset = offset

    def integers(self, maximum):
        if not 0 <= self.offset < maximum:
            raise ValueError("Invalid offset")
        return self.offset

    def permutation(self, n):
        return np.arange(n)[::-1]

    def shuffle(self, x):
        pass


class SamplingTests(unittest.TestCase):
    def test_exact_cdf_expectation(self):
        n = np.array([2, 3, 7, 13])
        for d in (1, 4, 25, 62, 267):
            observations = np.array(
                [
                    np.bincount(sampler.systematic(n, d, Offset(i)), minlength=len(n))
                    for i in range(n.sum())
                ]
            )
            np.testing.assert_array_equal(observations.sum(axis=0), d * n)
            self.assertTrue((observations >= n * d // n.sum()).all())
            self.assertTrue((observations <= (n * d + n.sum() - 1) // n.sum()).all())

    def test_rotation_across_boundaries(self):
        r = np.random.default_rng(711)
        for n in (2, 3, 5, 6, 7, 8, 9, 10, 11, 13, 17, 27, 87):
            k = min(6, n)
            records = []
            remaining = np.array([], dtype=np.int64)
            for _ in range(n * 2):
                block, remaining = sampler._rotate(n, k, remaining, r)
                self.assertEqual(len(np.unique(block)), k)
                records.extend(block.tolist())
            for cycle in np.asarray(records).reshape(-1, n):
                np.testing.assert_array_equal(np.sort(cycle), np.arange(n))

    def test_train_only_and_reproducibility(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            sampler.balanced_plan(rows.assign(split="val"), 0, 1)
        a = sampler.balanced_plan(rows, 3, 31)
        b = sampler.balanced_plan(rows.iloc[::-1], 3, 31)
        c = sampler.balanced_plan(rows, 4, 31)
        self.assertEqual(len(a), 31)
        digest = audit.coverage.plan_digest
        self.assertEqual(digest(a), digest(b))
        self.assertNotEqual(digest(a), digest(c))

    def test_batch_protocol_and_direct_loss(self):
        rows = fixture()
        sizes, charts, loss = sampler._rows(rows)
        plan = sampler.balanced_plan(rows, 2, 25)
        values = np.linspace(-1, 1, len(np.unique(charts)))
        data = audit.coverage.TrainingSet(rows)
        _, full_g = data.full.loss_gradient(values)
        nll = []
        for item, (_, groups) in zip(plan, sampler.draws(sizes, 2, 25), strict=True):
            ids, a, b, y, w = item
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(w.dtype, np.float32)
            self.assertEqual(y.dtype, np.float32)
            self.assertAlmostEqual(w.sum(dtype=float), 1, places=6)
            begin = 0
            for r in groups:
                i, j = np.triu_indices(len(r), 1)
                end = begin + len(i)
                np.testing.assert_array_equal(
                    np.asarray(ids)[a[begin:end]], charts[r[i]]
                )
                np.testing.assert_array_equal(
                    np.asarray(ids)[b[begin:end]], charts[r[j]]
                )
                np.testing.assert_array_equal(
                    y[begin:end], (np.sign(loss[r[j]] - loss[r[i]]) + 1) / 2
                )
                self.assertAlmostEqual(w[begin:end].sum(dtype=float), 0.25, places=7)
                begin = end
            self.assertEqual(begin, len(w))
            d = values[np.searchsorted(data.chart_ids, ids)]
            z = d[b] - d[a]
            nll.append(np.average(np.logaddexp(0, z) - y * z, weights=w.astype(float)))
        check = audit.simulate(data, values, full_g, 2, 25, "balanced")
        self.assertAlmostEqual(check["nll"], np.mean(nll), places=8)
        self.assertEqual(check["chart_forwards"], sum(len(item[0]) for item in plan))

    def test_no_repeat_in_joint_budget(self):
        # For actual train, period visits cannot use up one cycle until n<6.
        sizes = np.arange(2, 273)
        limit = np.minimum(6, sizes) * ((14216 * sizes + 249978 - 1) // 249978)
        self.assertTrue((limit <= sizes).all())

    def test_exchangeable_prefix(self):
        # One common off-diagonal covariance gives the known finite population
        # correction for drawing from a population of 100 without replacement.
        t = 20
        rows = audit.prefix_noise(t, 1.0, np.sqrt((100 - 4 * t) / 99))
        for row in rows:
            self.assertAlmostEqual(
                row["rmse_ratio"] ** 2, (100 - 4 * row["steps"]) / 99
            )

    def test_exact_variance_independent_of_chart_slots(self):
        data = audit.coverage.TrainingSet(fixture())
        v = np.linspace(0.1, 0.9, len(data.chart_ids))
        _, g = data.full.loss_gradient(v)
        rows = audit.design(data, v, g, steps=777)
        for row in rows:
            self.assertLessEqual(row["slots"], 24 + 1e-12)
            self.assertAlmostEqual(row["trace"], row["rel_rms"] ** 2 * 777 * (g @ g))


if __name__ == "__main__":
    unittest.main()
