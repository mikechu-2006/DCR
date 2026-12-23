"""Combo92 dataset, objective, and sampling checks without test access."""

import itertools

import numpy as np
import pandas as pd
import pytest
import torch

from scripts import cnn_sv35_combo92_data as data, cnn_sv35_combo92_train as trainer
from scripts import cnn_sv35_combo92_eval as ev


def test_reject_test_rebuild():
    for fn in (data.load, data.generate):
        with pytest.raises(ValueError):
            fn("test")


def test_fixed_noise_loss():
    x = torch.tensor([-100.0, -7.0, -0.5, 0.0, 1.0, 5.0, 100.0], requires_grad=True)
    y = torch.tensor([1.0, 0.0, 0.5, 1.0, 0.0, 1.0, 0.0])
    v = trainer.FixedNoise.binary_cross_entropy_with_logits(x, y, "none")
    np.testing.assert_allclose(
        v.detach(), ev.losses(x.detach().numpy().astype(float), y.numpy(), 1.0, 0.015), atol=2e-7
    )
    assert torch.isfinite(v).all()
    v.sum().backward()
    s = x.detach().double().sigmoid()
    p = 0.015 + 0.97 * s
    grad = (p - y) * 0.97 * s * (1 - s) / (p * (1 - p))
    torch.testing.assert_close(x.grad.double(), grad, atol=1e-7, rtol=1e-4)
    assert v[0].item() == pytest.approx(-np.log(0.015))


def test_beta_and_no_test_fitting():
    for floor in (0, 0.015):
        z = np.arange(-6, 7, dtype=float)
        y = floor + (1 - 2 * floor) / (1 + np.exp(-1.3 * z))
        assert ev.fit(z, y, np.ones_like(z), floor) == pytest.approx(1.3, rel=1e-5)
    with pytest.raises(ValueError):
        ev.calibrate(ev.SimpleNamespace(split="test"), {})


def test_sampling_eligible_edges():
    # Singletons and all-high groups are inaccessible. The remaining group has several
    # eligible six-chart subsets with different numbers of valid pairs.
    rows = pd.DataFrame(
        dict(
            player_id=[1] * 8 + [2, 2, 3],
            beatmap_id=np.arange(11),
            split="train",
            high=[True] * 4 + [False] * 4 + [True, True, False],
            loss=[-6.0, -7.0, -8.0, -9.0, -4.0, -3.8, -3.6, -3.4, -7.0, -6.0, -4.0],
        )
    )
    draws = data.plan_for(rows, [130, 500], [7280, 28000])
    eligible = {(i, j): 0.0 for i, j in itertools.combinations(range(8), 2) if j >= 4}
    for ids, a, b, y, w in draws:
        assert max(ids) < 8 and len(ids) == len(set(ids))
        assert w.sum() == pytest.approx(1.0)
        for i, j, t, m in zip(np.array(ids)[a], np.array(ids)[b], y, w, strict=True):
            assert (rows.loss[i] < rows.loss[j]) == t
            eligible[tuple(sorted([i, j]))] += m
    expected = len(draws) / len(eligible)
    np.testing.assert_allclose(list(eligible.values()), expected, rtol=0.12)


def test_gentle_group_weight_is_correct_with_forbidden_pairs():
    from scripts.cnn_sv35_combo92_gap import preference

    # Two periods with different numbers of eligible edges, >6 records, and forbidden edges.
    # Enumerate possible 6-record proposals and the two acceptance probabilities.
    expected, achieved = {}, {}
    for period, (n, h) in enumerate(((7, 2), (8, 6))):
        distance = np.linspace(0, 7, n)
        pairs = [(i, j) for i, j in itertools.combinations(range(n), 2) if j >= h]
        r = {(i, j): preference(distance[j] - distance[i], "gentle") for i, j in pairs}
        for pair, value in r.items():
            expected[period, pair] = 2 * value / (n - 1)
            achieved[period, pair] = 0.0
        groups = list(itertools.combinations(range(n), 6))
        valid = [[pair for pair in pairs if set(pair).issubset(group)] for group in groups]
        group_total = sum(len(sub) for sub in valid)
        for sub in valid:
            if not sub:
                continue
            first = len(pairs) * 2 / (n - 1) * len(sub) / group_total
            mass = sum(r[pair] for pair in sub)
            acceptance = mass / len(sub)
            for pair in sub:
                achieved[period, pair] += first * acceptance * r[pair] / mass
    for pair in expected:
        assert achieved[pair] == pytest.approx(expected[pair])


def test_gentle_schedule_matches_preview():
    from scripts import cnn_sv35_combo92_gentle as control
    from scripts import cnn_sv35_combo92_gap as gap

    if not gap.OUT.exists() or not (control.PLAN / "1.npz").exists():
        pytest.skip("Local schedule not built")
    digest = trainer.job.read(gap.OUT)["preview"]["gentle"]["digest"]
    draws = data.archive.unpack(control.PLAN / "1.npz")
    assert data.train.plan_digest(draws) == digest
    assert len(draws) == 5314 and sum(len(x[3]) for x in draws) == 300034
    assert all(np.all(w > 0) and np.isclose(w.sum(), 1.0) for *_, w in draws)
