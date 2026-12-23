"""Val-only calibration, rank targets and paired Factor50 interactions."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.special import expit

from scripts import cnn_sv35_factor_eval as ev


def panel():
    gen = np.random.default_rng(213)
    d, u = gen.normal(size=40), gen.normal(scale=0.25, size=40)
    i, j = np.triu_indices(len(d), 1)
    w = gen.random(len(i)) + 0.1
    z = (d[j] - d[i]) / np.sqrt((np.exp(2 * u[i]) + np.exp(2 * u[j])) / 2)
    y = gen.binomial(1, 0.1 + 0.8 * expit(1.3 * z)).astype(float)
    ds = SimpleNamespace(
        split="val",
        ia=i,
        ib=j,
        y=y,
        weight=w,
        ids=list(range(len(d))),
        account=gen.integers(75, size=len(z)),
    )
    return ds, np.arange(len(d)) // 2, d, u, z


def test_crossfit_excludes_both_families_and_reuses_cache(tmp_path):
    ds, family, d, u, z = panel()
    folds = list(ev.link.cv.make_folds(ds, family, "family"))
    path = tmp_path / "fits.json"
    values, fit = ev.cached_fit(ds, folds, (d, u), path, {"source": "a"}, "scores")
    for key, cal, held in folds:

        def endpoint_families(batch):
            return set(family[np.r_[ds.ia[batch], ds.ib[batch]]])

        assert not endpoint_families(cal) & endpoint_families(held)
        for k in ev.KINDS:
            b, e, r = fit[k][key]
            assert 0 < b and 0 <= e <= 0.25 and 0 <= r <= 1
            assert (k == "floor" or e == 0) and (k == "sat" or r == 0)
            t = b * z[held]
            p = e + (1 - 2 * e) * expit(t / (1 + r * abs(t)))
            y = ds.y[held]
            np.testing.assert_allclose(values[k][held], -y * np.log(p) - (1 - y) * np.log1p(-p))
    np.testing.assert_array_equal(values["acc"], (z > 0) == ds.y)
    with patch.object(ev.link, "calibrate", side_effect=AssertionError("refit")):
        restored, _ = ev.cached_fit(ds, folds, (d, u), path, {"source": "a"}, "scores")
        for k, v in values.items():
            np.testing.assert_array_equal(restored[k], v)
        with pytest.raises(AssertionError, match="refit"):
            ev.cached_fit(ds, folds, (d, u), path, {"source": "b"}, "scores")
    ds.split = "test"
    with pytest.raises(ValueError, match="validation"):
        ev.crossfit(ds, folds, d, u, fit)


def test_pairwise_intervals_and_cleaning_sampling_interaction():
    ds, family, _, _, z = panel()
    values = {
        f"{r}.{k}.{c}": {0: z + i, 1: i - 0.5 * z}
        for i, r in enumerate(ev.ARMS)
        for k in ev.KINDS
        for c in (*ev.KINDS, "acc")
    }
    values["D.floor.floor"] = {0: 4 + z, 1: 3 - 2 * z}
    mask = ds.y > 0
    res = ev.paired(ds, family, mask, values, draws=200)
    name = "matched/D/floor-sat"
    rec = res["contrasts"][name]
    w = ds.weight[mask]
    np.testing.assert_allclose(rec["deltas"], [1, np.average(-1.5 * z[mask], weights=w)])
    d = ev.length
    singles = {k: np.mean(list(v.values()), axis=0)[mask] for k, v in values.items()}
    pair = [("D.floor.floor", "D.sat.sat")]
    bounds = d.account_intervals(ds.account[mask], w, singles, pair, 200)
    np.testing.assert_allclose(rec["account95"], bounds["D.floor.floor-D.sat.sat"])
    loo = d.leave_family(family[ds.ia[mask]], family[ds.ib[mask]], w, singles, pair)
    np.testing.assert_allclose(
        rec["leave_family"], [loo["D.floor.floor-D.sat.sat"][k] for k in ("min", "max")]
    )
    np.testing.assert_allclose(
        res["contrasts"]["matched/D-C-B+A/floor-sat"]["deltas"], rec["deltas"]
    )
    np.testing.assert_allclose(res["contrasts"]["sat/D/floor-sat"]["deltas"], [0, 0])
    partial = ev.paired(ds, family, mask, {"D.floor.floor": values["D.floor.floor"]}, draws=200)
    assert "contrasts" not in partial


def test_consensus_uses_accounts_and_ignores_ties():
    # First pair has 10 voters. Second has only 9 despite 20 repetitions by
    # one dissenter. Third has 10 voters and a tie.
    account = np.r_[np.arange(10), np.arange(9), np.zeros(20, dtype=int), np.arange(10)]
    pair = np.r_[np.zeros(10, dtype=int), np.ones(29, dtype=int), np.full(10, 2)]
    left = account % 2 == 0
    sign = np.r_[np.ones(10), np.zeros(29), np.arange(10) % 2]
    ds = SimpleNamespace(
        ids=list(range(4)),
        account=account,
        ia=np.where(left, pair, pair + 1),
        ib=np.where(left, pair + 1, pair),
        y=np.where(left, sign, 1 - sign),
    )
    d = np.arange(4)
    out = ev.consensus(ds, {"D.floor": {0: d, 1: -2 * d}})
    assert out["pairs"] == 1
    assert out["models"]["D.floor"] == dict(mean=0.5, ensemble=0, by_seed={0: 1, 1: 0})


@pytest.mark.parametrize("kind,shape", [("bt", 0.0), ("sat", 0.2), ("floor", 0.02), ("floor", 0.0)])
def test_gradient_profile_matches_training_derivative(kind, shape):
    import torch
    from scripts import cnn_sv35_factor_train as run

    ds, _, d, u, z = panel()
    x = torch.tensor(z, dtype=torch.double, requires_grad=True)
    pars = torch.tensor([0.2, shape], dtype=torch.double)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        run.logits(x, pars, kind), torch.tensor(ds.y), reduction="sum"
    )
    (g,) = torch.autograd.grad(loss, x)
    mass = g.abs().numpy() * ds.weight / np.exp(0.2)
    masks = {"reversed": ds.y == 0, "forward": ds.y == 1}
    got = ev.gradient_profile(ds, masks, d, u, kind, pars.numpy())
    for name, mask in masks.items():
        np.testing.assert_allclose(got[name]["gradient_share"], mass[mask].sum() / mass.sum())
        np.testing.assert_allclose(got[name]["mean_abs"], mass[mask].sum() / ds.weight[mask].sum())
