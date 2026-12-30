"""Deterministic checks for known-chart, disjoint-account diagnostics."""

import numpy as np
import pytest

from dcr import beatsaber_pairs as bs
from scripts import beatsaber_player_oracle as po
from scripts import beatsaber_overfit as replay


def example():
    rows = np.array(
        [
            (1, 0, 0, 0.8),
            (1, 0, 0, 0.9),
            (1, 0, 1, 0.7),
            (1, 0, 2, 0.8),
            (1, 1, 1, 0.6),
            (1, 1, 2, 0.9),
            (2, 1, 0, 0.7),
            (3, 0, 0, 0.8),
            (3, 0, 1, 0.8),
            (3, 1, 0, 0.7),
            (3, 1, 1, 0.9),
        ],
        dtype=bs._DTYPE,
    )
    boards = dict(zip("abc", "xyz"))
    fake = bs.Pairs("val", list(boards), np.array(list("xyz")), None, None, None)
    return po.pack_users(rows[::-1].copy(), boards, fake.families, fake)


def test_accounts_retained_after_best_selection_and_singletons():
    table, users, counts = example()
    np.testing.assert_array_equal(users, [1, 1, 3, 3])
    assert counts == dict(
        accounts=2, periods=4, records=9, boards=3, families=3, pairs=6
    )
    np.testing.assert_array_equal(table.offsets, [0, 3, 5, 7, 9])
    assert table.acc[0] == 0.9
    with pytest.raises(ValueError):
        po.development_rows(None, table)


def test_aggregate_likelihood_and_gradient_match_raw_edges():
    table, _, _ = example()
    raw = replay.pair_table(table)
    a, b, y, w = raw
    assert np.count_nonzero(y == 0.5) == 1
    np.testing.assert_allclose(w.sum(), 9)
    grouped = po.compress(3, *raw)
    d = np.array([-0.2, 0.3, -0.1])
    u = np.array([0.1, 0.4, -0.2])
    for du in [True, False]:
        orig = po.oracle.objective(d, u, *raw, du)
        compact = po.oracle.objective(d, u, *grouped, du)
        for x1, x2 in zip(orig, compact):
            np.testing.assert_allclose(x1, x2, atol=1e-12)


def test_new_chart_pool_rebuilds_periods_and_signs():
    table, _, _ = example()
    small = replay.filtered(table, np.array([0, 2]))
    np.testing.assert_array_equal(small.offsets, [0, 2])
    np.testing.assert_array_equal(small.index, [0, 1])
    a, b, y, w = replay.pair_table(small)
    assert w[0] == 2 and y[0] == 1
    d = np.array([-0.5, 0.5])
    result = replay.metrics((a, b, y, w), (d, d * 0), 1.0)
    assert result["acc"] == 1.0
    assert np.isclose(result["raw_bce"], np.log1p(np.exp(-1)))


def test_known_and_new_package_change_intervals_follow_shared_draws():
    # There is support for every distinct package even in degenerate bootstrap draws.
    t = bs.Pairs(
        "diagnostic",
        list("abcd"),
        np.array(["x", "x", "y", "y"]),
        np.array([0, 4]),
        np.arange(4),
        np.array([0.9, 0.8, 0.7, 0.6]),
    )
    pairs = replay.pair_table(t)
    x = np.ones(len(pairs[0]))
    samples = replay.acc_bootstrap(t, pairs, {"plus": x, "minus": -x}, 123)
    np.testing.assert_allclose(samples["plus"], 1.0)
    np.testing.assert_allclose(samples["minus"], -1.0)
    np.testing.assert_allclose(replay.interval(samples)["plus"], [1.0, 1.0, 1.0])


def test_stem64_replay_follows_saved_width_seed_and_chart_order(tmp_path):
    import torch

    root = tmp_path / "seed0"
    root.mkdir()
    config = {"stem": [64, 64, 96], "seed": 0}
    ckpt = root / "state_300000.pt"
    torch.save(
        dict(
            config=config,
            seen=300000,
            log_beta=torch.zeros(()),
            model={
                f"conv{k}.weight": torch.zeros(w, 1, 1)
                for k, w in enumerate(config["stem"], 1)
            },
        ),
        ckpt,
    )
    val = root / "val_300000.npz"
    np.savez(val, d=[1.0, -1.0], u=[0.4, 0.1])
    path = tmp_path / "seed0_300000.npz"
    params = dict(
        ids=[2, 0], d=[0.2, 0.3], u=[0.1, -0.1], beta=1.0, sha=replay.digest(ckpt)
    )
    np.savez(path, **params)

    def check(cfg=config, expected=replay.digest(val)):
        return replay.read_snapshot(
            tmp_path,
            0,
            300000,
            3,
            np.array([0, 2]),
            folder=tmp_path,
            config=cfg,
            expected=expected,
        )

    seen, hold, beta = check()
    np.testing.assert_allclose(seen, [[0.3, 0.2], [-0.1, 0.1]])
    np.testing.assert_allclose(hold, [[1.0, -1.0], [0.4, 0.1]])
    assert beta == 1
    with pytest.raises(ValueError, match="metadata"):
        check(dict(config, stem=[96, 96, 96]))
    with pytest.raises(ValueError, match="validation"):
        check(expected="wrong")
    for override in (dict(ids=[1, 2]), dict(beta=0.7), dict(sha="wrong")):
        np.savez(path, **(params | override))
        with pytest.raises(ValueError):
            check()


def test_stem64_gap_reports_paired_percentage_point_differences():
    fixed = dict(
        seed=42,
        train_boards=512,
        train_packages=395,
        new_accounts=33,
        new_records=99,
        new_pairs=120,
    )

    def report(x, y):
        return dict(
            fixed,
            times={
                str(t): dict(
                    known_ensemble_acc=a, new_ensemble_acc=b, plan_counts=[10, 11, 12]
                )
                for t, (a, b) in zip(replay.TIMES, [x, y])
            },
        )

    base = report((0.72, 0.70), (0.74, 0.71))
    narrow = report((0.72, 0.71), (0.73, 0.72))
    paired = {
        "known": {"200000": np.zeros(3), "300000": np.full(3, -0.01)},
        "new": {"200000": np.full(3, 0.01), "300000": np.full(3, 0.01)},
    }
    result = replay.gap_comparison(narrow, base, paired)
    np.testing.assert_allclose(result["300000"]["new"], 1.0)
    np.testing.assert_allclose(result["300000"]["known_minus_new"], -2.0)
    np.testing.assert_allclose(result["gap_change_300k_minus_200k"], -1.0)
    with pytest.raises(ValueError, match="population"):
        replay.gap_comparison(narrow, dict(base, seed=99), paired)
    with pytest.raises(ValueError, match="Stale"):
        replay.gap_comparison(base, narrow, paired)
