"""Controls for A995 paired whole-period training."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import cnn_sv35_period_plan as plan, cnn_sv35_period_eval as ev


def test_equal_score_is_not_reversed_and_strict_thresholds():
    # S5 = 15625 / 200 for the first pair and 3125 / 20 for the second.
    r = pd.DataFrame(
        dict(
            player_id=np.repeat([0, 1, 2, 3], 2),
            score=[0, 6, 0, 5, 0, 8, 6, 0],
            n_plays=[100, 100, 10, 10, 2, 2, 3, 3],
            loss=np.log([0.05, 0.03, 0.05, 0.03, 0.04, 0.04, 0.04, 0.02]),
        )
    )
    _, _, far, m = plan.masks(r)
    np.testing.assert_array_equal(far, [1, 0, 0, 0])
    np.testing.assert_array_equal(m["B"], [1, 0, 0, 0])
    np.testing.assert_array_equal(m["C"], [0, 1, 0, 0])


def test_paired_draws_keep_the_original_slots_and_do_not_sample_dropped_segments():
    n = np.array([1, 2, 4, 6, 9, 3])
    rows = pd.DataFrame(
        dict(
            beatmap_id=np.arange(sum(n)),
            player_id=np.repeat(np.arange(len(n)), n),
            split="train",
            loss=-np.arange(sum(n), dtype=float),
        )
    )
    m = dict(
        B=np.array([False, True, False, False, False, False]),
        C=np.array([False, True, True, False, False, False]),
    )
    for s in range(3):
        draws, replaced, shared = plan.replay(rows, n, m, s, 73)
        original = plan.p4.history.sample_plan(rows, s, budget=sum(len(t[3]) for t in draws["A"]))
        assert plan.train.plan_digest(original) == plan.train.plan_digest(draws["A"])
        assert replaced["C"] > replaced["B"] > 0
        assert 0 < shared < 73 * 4
        for key in m:
            for ids, i, j, y, w in draws[key]:
                assert all(not m[key][v] and n[v] > 1 for v in rows.player_id.to_numpy()[ids])
                loss = rows.loss.to_numpy()[ids]
                np.testing.assert_array_equal(y, loss[i] < loss[j])
                np.testing.assert_allclose(w.sum(), 1.0, atol=1e-6)
        same = plan.replay(rows, n, dict(B=m["C"], C=m["C"]), s, 73)[0]
        # Changing B can consume different candidate RNG values on B-only acceptance.
        # It cannot change the original A stream. Identical rules must agree on every slot.
        assert plan.train.plan_digest(same["A"]) == plan.train.plan_digest(original)
        assert plan.train.plan_digest(same["B"]) == plan.train.plan_digest(same["C"])


def test_test_requires_fixed_beta(monkeypatch):
    ds = SimpleNamespace(split="test")
    monkeypatch.setattr(ev.cv, "fit_slope", lambda *_: pytest.fail("test fit"))
    x = np.array([1.0, -0.5])
    for invalid in [None, 0.0, float("nan")]:
        with pytest.raises(ValueError):
            ev.logits(ds, x, None, invalid)
    np.testing.assert_array_equal(ev.logits(ds, x, None, 2.0)[0], x * 2)


def test_same_validation_fit_excludes_both_families():
    family = np.arange(20)
    i, j = np.triu_indices(len(family), 1)
    ds = SimpleNamespace(split="val", ia=i, ib=j, weight=np.ones(len(i)), y=(j % 2).astype(float))
    folds = list(ev.cv.make_folds(ds, family, "family"))
    for _, train, test in folds:
        assert not set(np.r_[i[train], j[train]]) & set(np.r_[i[test], j[test]])
    z, b = ev.logits(ds, np.ones(len(i)), folds)
    assert np.isfinite(z).all() and b > 0
