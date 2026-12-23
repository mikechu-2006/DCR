"""Enumerate the exact minibatch distribution on tiny player periods."""

from itertools import combinations
from types import SimpleNamespace
import unittest

import numpy as np

from scripts import cnn_sv35_oracle_noise as noise


class NoiseTests(unittest.TestCase):
    def test_finite_population(self):
        rng = np.random.default_rng(28)
        sizes = np.array([2, 4, 6, 7, 9])
        chart = np.concatenate([rng.choice(13, n, replace=False) for n in sizes])
        left, right = np.array(
            [
                p
                for n, o in zip(sizes, np.cumsum(sizes) - sizes)
                for p in combinations(range(o, o + n), 2)
            ]
        ).T
        coeff = rng.normal(size=len(left))
        x = rng.normal(size=13)
        data = SimpleNamespace(
            chart=chart,
            chart_ids=np.arange(13),
            left=left,
            right=right,
            period=np.repeat(np.arange(len(sizes)), sizes),
            sizes=sizes,
        )
        grads, reg, prob = [], [], []
        for n, o in zip(sizes, np.cumsum(sizes) - sizes):
            subsets = list(combinations(range(o, o + n), min(n, 6)))
            for subset in subsets:
                mask = np.isin(left, subset) & np.isin(right, subset)
                g = np.zeros(13)
                np.add.at(g, chart[right[mask]], coeff[mask])
                np.add.at(g, chart[left[mask]], -coeff[mask])
                grads.append(g / mask.sum())
                r = np.zeros(13)
                take = chart[list(subset)]
                r[take] = 2 * noise.run.MSE_SCALE * x[take] / len(take)
                reg.append(r)
                prob.append(n / sizes.sum() / len(subsets))
        for (mu, second), values in (
            (noise.moment(data, coeff), grads),
            (noise.regression(data, x), reg),
        ):
            np.testing.assert_allclose(
                mu, np.average(values, weights=prob, axis=0), atol=1.0e-14
            )
            self.assertAlmostEqual(
                second,
                float(np.dot(prob, np.sum(np.square(values), axis=1))),
                places=12,
            )


if __name__ == "__main__":
    unittest.main()
