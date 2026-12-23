"""Checks for the C training loader and coupled sampling policies."""

import numpy as np
import pandas as pd
import pytest

from dcr import cnn_p4_period_c as clean
from scripts import cnn_sv35_lambda_plan as plan


def test_power_law_uses_conditional_rms_and_right_edges():
    r = np.array([2.0, 4.0, 3.0])
    prop = np.array([0.1, 0.3, 0.6])
    entry = np.array([0.4, 0.8]), r
    probs = np.array([plan.probabilities(z, entry) for z in (0.0, 0.4, 0.8)])
    for j, power in enumerate((1, 3)):
        got = prop * probs[:, j]
        expected = prop * r**power
        np.testing.assert_allclose(got / got.sum(), expected / expected.sum())
    assert plan.probabilities(4.0, None) == (1.0, 1.0)


def test_strata_sample_periods_proportional_to_size():
    n = [1, 2, 6, 9, 7]
    rows = pd.DataFrame(
        dict(player_id=np.repeat(np.arange(5), n), fold=np.repeat([0, 0, 0, 0, 1], n))
    )
    cells = plan.cells(rows)
    assert set(cells) == {(0, 2), (0, 6), (1, 6)}
    starts, sizes, cdf = cells[0, 6]
    np.testing.assert_array_equal(starts, [3, 9])
    np.testing.assert_array_equal(sizes, [6, 9])
    np.testing.assert_allclose(cdf, [0.4, 1.0])


def test_shared_anchors_fallback_and_gentle_within_group(monkeypatch):
    rows = pd.DataFrame(
        dict(
            player_id=np.repeat(np.arange(4), 3),
            fold=np.repeat([0, 1, 2, 3], 3),
            beatmap_id=np.arange(12),
            chart=np.arange(12),
            loss=np.arange(12) * 0.1,
        )
    )
    group = np.arange(12).reshape(4, 3)
    monkeypatch.setattr(plan, "anchors", lambda *_: [group])
    batch = plan.base.batch(group, rows.beatmap_id.to_numpy(), rows.loss.to_numpy())
    ref = dict(steps=[1], digest=plan.base.train.plan_digest([batch]))
    ha = np.tile([0.0, 0.1, 4.0], 4)
    d = np.tile(ha, (5, 1))
    count = np.ones_like(d)
    count[1, 4] = 0
    policy = {(f, 3): (np.array([]), np.ones(1)) for f in (0, 1, 3)}
    plans, shared, unchanged = plan.sample(
        rows, (d, 0 * d, count, np.ones(5)), ha, policy, 0, ref
    )
    assert unchanged == 2 and shared["L1"] == shared["L3"] == 4
    for name, (b,) in plans.items():
        ids, i, j, y, w = b
        np.testing.assert_allclose(w.reshape(4, 3).sum(axis=1), 0.25)
        a, c = np.array(ids)[i], np.array(ids)[j]
        np.testing.assert_array_equal(a // 3, np.repeat(np.arange(4), 3))
        np.testing.assert_array_equal(a // 3, c // 3)
        np.testing.assert_array_equal(y, a < c)
        if name == "Gentle":
            pref = plan.sam.gap.preference(abs(ha[a] - ha[c]), "gentle").reshape(4, 3)
            pref[1:3] = 1
            np.testing.assert_allclose(
                w.reshape(4, 3), 0.25 * pref / pref.sum(axis=1, keepdims=True)
            )
        else:
            np.testing.assert_allclose(w, 1 / 12)


@pytest.mark.parametrize("part", ["val", "test"])
def test_original_heldout_passthrough(monkeypatch, part):
    obj = object()
    monkeypatch.setattr(
        clean.p4, "load_records", lambda split: obj if split == part else pytest.fail()
    )
    monkeypatch.setattr(
        plan.base, "reference", lambda: pytest.fail("heldout filtering")
    )
    assert clean.load_records(part) is obj


def test_other_budgets_sample_clean_train(monkeypatch):
    rows = pd.DataFrame(
        dict(split="train", player_id=[1, 1], beatmap_id=[1, 2], loss=[-3.0, -4.0])
    )
    monkeypatch.setattr(
        clean, "load_records", lambda part: rows if part == "train" else pytest.fail()
    )
    draws = clean.training_plan(1, 7)
    assert len(draws) == 2
    assert all(sorted(x[0]) == [1, 2] for x in draws)
