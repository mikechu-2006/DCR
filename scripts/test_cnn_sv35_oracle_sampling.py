import numpy as np
import pandas as pd
from scipy.optimize import approx_fprime
from scipy.special import expit

from scripts import cnn_sv35_oracle_sampling_groups as groups

sam = groups.sam


def test_information_is_expected_gradient_energy():
    x = np.array([0.4, 1.6, 0.1, -0.2])

    def z(x):
        return sam.geometry(x[1] - x[0], x[2], x[3], 0.9)[1]

    p = expit(z(x))
    gd, gu = 0.0, 0.0
    for y, mass in ((0, 1 - p), (1, p)):
        g = approx_fprime(x, lambda t: np.logaddexp(0, z(t)) - y * z(t), 1e-7)
        gd += mass * (g[:2] @ g[:2])
        gu += mass * (g[2:] @ g[2:])
    np.testing.assert_allclose(
        sam.info(*sam.geometry(1.2, 0.1, -0.2, 0.9)), [gd, gu], atol=1e-7
    )
    di, ui = sam.info(*sam.geometry(0.0, 0.1, -0.2, 0.9))
    assert di > 0 and ui == 0


def test_group_gradient_folds_and_directions():
    # One group per account fold. Two comparisons share a chart.
    fold = np.repeat(np.arange(5), 2)
    a, b = np.zeros(10, dtype=int), np.tile([1, 2], 5)
    d = np.outer(np.arange(1, 6), [0.0, 0.5, 0.2])
    u = np.tile([0.1, -0.2, 0.3], (5, 1))
    beta = np.ones(5)
    tab = (d, u, np.ones_like(d), beta)
    sample = (a, b, fold, np.tile([0.0, 1.0], 5), fold, fold * 6 + a, fold * 6 + b)
    mom, pilot = groups.describe(sample, tab, d[0])
    _, ev = groups.describe(sample, tab, d[0], mom)
    np.testing.assert_equal(pilot["fold"], (np.arange(5) - 1) % 5)
    np.testing.assert_equal(ev["fold"], np.arange(5))

    def loss(x):
        z = sam.geometry(x[b[:2]] - x[0], x[3], x[4:], 1.0)[1]
        return (np.logaddexp(0, z) - np.array([0.0, 1.0]) * z).mean()

    grad = approx_fprime(np.r_[d[0], u[0]], loss, 1e-7)
    np.testing.assert_allclose(
        ev["energy"][0],
        0.5 * (grad[:3] @ grad[:3] / mom[0, 0] + grad[3:] @ grad[3:] / mom[1, 0]),
        atol=1e-7,
    )
    opposite = (*sample[:3], 1 - sample[3], *sample[4:])
    _, flipped = groups.describe(opposite, tab, d[0], mom)
    for key in ("joint", "z", "gentle"):
        np.testing.assert_array_equal(flipped[key], ev[key])


def test_rms_allocation_and_reweighting():
    base = dict(
        z=np.arange(1000.0),
        m=np.full(1000, 15),
        keep=np.ones(1000, bool),
        fold=np.zeros(1000),
    )
    cal = dict(**base, energy=np.repeat(np.arange(1, 6.0) ** 2, 200))
    policy = groups.learn(cal, "z")
    r = groups.tilt(base, policy, "z")
    np.testing.assert_allclose(r, np.sqrt(cal["energy"]) / 3.0)
    assert (cal["energy"] / r).mean() < cal["energy"].mean()
    base["keep"][1] = False
    base["m"][3] = 1
    r = groups.tilt(base, policy, "z")
    assert r[1] == r[3] == 1.0
    gradient = np.random.default_rng(3).normal(size=(1000, 2))
    np.testing.assert_allclose((r / len(r)) @ (gradient / r[:, None]), gradient.mean(0))


def test_group_masks():
    rows = pd.DataFrame(
        dict(
            player_id=[1, 1, 1, 2, 2, 3],
            chart=np.arange(6),
            beatmap_id=np.arange(6),
            fold=[0, 0, 0, 1, 1, 2],
            high=[True, True, False, False, False, False],
            loss=[-7.0, -6.0, -3.0, -3.0, -4.0, -3.0],
        )
    )
    a, b, f, y, t, _, _ = sam.groups(rows, 22, 1000)
    assert not np.any((a < 2) & (b < 2))
    assert set(f) == {0, 1}
    assert set(np.bincount(t)) == {1, 2}
    np.testing.assert_equal(
        y, (rows.loss.to_numpy()[a] < rows.loss.to_numpy()[b]).astype(float)
    )
