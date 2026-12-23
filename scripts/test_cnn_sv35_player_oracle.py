import numpy as np
import pytest
from scipy.optimize import approx_fprime

from scripts import cnn_sv35_player_oracle as po


@pytest.mark.parametrize("du", [False, True])
def test_direction_and_gradient(du):
    d = np.array([-1.0, 0.0, 0.8])
    u = np.array([0.2, -0.1, 0.05]) if du else np.zeros(3)
    a = np.array([0, 1, 2, 1])
    b = np.array([2, 2, 1, 0])
    y = np.array([1.0, 0.0, 0.5, 1.0])
    w = np.array([0.2, 0.5, 1.0, 0.3])

    def calc(z):
        return po.objective(z[:3], z[3:], a, b, y, w, du)

    x = np.r_[d, u]
    val, gd, gu = calc(x)
    np.testing.assert_allclose(
        np.r_[gd, gu], approx_fprime(x, lambda z: calc(z)[0], 1e-7), atol=2e-7
    )
    g, r = po.oriented(d, u, a, b, y)
    np.testing.assert_allclose(r, [0.0, 1.0, 0.5, 1.0])
    q = po.reversal(g, (1.0, 0.0, 0.0))
    np.testing.assert_allclose(val, -w @ (r * np.log(q) + (1 - r) * np.log1p(-q)))
    np.testing.assert_allclose(po.oriented(d, u, b, a, 1 - y), (g, r))


@pytest.mark.parametrize(
    "kind,params",
    [
        ("bt", (1.17, 0.0, 0.0)),
        ("fixed", (0.8, 0.015, 0.0)),
        ("floor", (1.1, 0.046, 0.0)),
        ("sat", (1.5, 0.0, 0.13)),
    ],
)
def test_recover_link(kind, params):
    x = np.linspace(0.0, 10.0, 1001)
    y = po.reversal(x, params)
    w = np.linspace(1.0, 2.0, len(x))
    np.testing.assert_allclose(po.calibrate(x, y, w, kind), params, atol=1e-5)


def test_account_counts():
    # Same account with multiple periods, repeated pair and reversed order.
    counts = po.support(
        np.array([0, 1, 1, 2]), np.array([1, 0, 2, 1]), np.array([0, 0, 0, 1]), 4
    )
    assert counts.tolist() == [1, 2, 2, 0]


def test_disjoint_rotations(monkeypatch, tmp_path):
    import json

    rng = np.random.default_rng(2)
    user = np.repeat(np.arange(150), 4)
    fold = np.arange(150) % 5
    # Each fold also has one private chart with no support in other folds.
    a = np.tile([0, 1, 0, 1], 150)
    b = np.tile([1, 2, 2, 0], 150)
    b[3::4] = 3 + fold
    y = rng.integers(2, size=len(a)).astype(float)
    monkeypatch.setattr(po, "ROOT", tmp_path)
    monkeypatch.setattr(po, "read", lambda _: (a, b, y, np.ones(len(a)), user, fold, 8))
    po.run("a995")
    rep = json.loads((tmp_path / "a995.json").read_text())
    assert all((s["fit"], s["cal"], s["eval"]) == (360, 90, 90) for s in rep["folds"])
    assert rep["results"]["all"]["weight"] == 0.75
    assert rep["results"]["dense"] == rep["results"]["all"]
