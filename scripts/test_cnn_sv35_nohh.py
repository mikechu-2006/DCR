"""Check eligibility, unchanged sampling weights, both stages and reference models."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from scripts import cnn_sv35_nohh_plan as plan, cnn_sv35_nohh_train as run


def test_only_double_high_removed():
    ell = np.array([np.log1p(-0.999), np.log1p(-0.996), np.log1p(-0.995), np.log1p(-0.91)])
    rows = pd.DataFrame(
        dict(player_id=0, beatmap_id=np.arange(4), loss=ell, split="train", high=ell < np.log1p(-0.995))
    )
    with patch.object(plan.sampler, "SEED", 42):
        draws = plan.sampler.plan_for(rows, [2, 6], [40, 120])
    for ids, i, j, y, w in draws:
        a, b = np.array(ids)[i], np.array(ids)[j]
        assert not np.any((a < 2) & (b < 2))
        assert {tuple(sorted(pair)) for pair in zip(a, b)} == {(0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}
        np.testing.assert_array_equal(y, ell[a] < ell[b])
        np.testing.assert_allclose(w, 1 / len(y))
        assert w.sum() == pytest.approx(1.0)


def test_allowed_pair_marginal():
    # One 2-record period and one 4-record period (HH disallowed).
    ell = np.log1p(-np.array([0.91, 0.93, 0.999, 0.997, 0.95, 0.94]))
    rows = pd.DataFrame(
        dict(
            player_id=[0, 0, 1, 1, 1, 1],
            beatmap_id=np.arange(6),
            loss=ell,
            split="train",
            high=ell < np.log1p(-0.995),
        )
    )
    # Stable target is between the expected mass from four and six groups.
    with patch.object(plan.sampler, "SEED", 42):
        draws = plan.sampler.plan_for(rows, [1000, 3000], [17000, 51000])
    mass = np.zeros((6, 6))
    for ids, i, j, y, w in draws:
        a, b = np.array(ids)[i], np.array(ids)[j]
        np.add.at(mass, (np.minimum(a, b), np.maximum(a, b)), w)
    expected = np.zeros_like(mass)
    expected[0, 1] = 2.0
    for i, j in [(2, 4), (2, 5), (3, 4), (3, 5), (4, 5)]:
        expected[i, j] = 2 / 3
    np.testing.assert_allclose(mass / len(draws), expected / expected.sum(), atol=0.01)


@pytest.mark.parametrize("seed", range(3))
def test_archive(seed):
    if not (plan.PLAN / "plans.json").exists():
        pytest.skip("Prepare local plans first")
    ref = run.job.read(plan.PLAN / "plans.json")["plans"][str(seed)]
    path = plan.PLAN / f"{seed}.npz"
    with np.load(path, allow_pickle=False) as arr:
        assert set(arr.files) == {"ids", "ci", "pi", "a", "b", "w", "y"}
        assert set(np.unique(arr["y"])) <= {0.0, 0.5, 1.0}
        assert np.all(arr["w"] > 0)
        np.testing.assert_allclose(np.add.reduceat(arr["w"], arr["pi"][:-1]), 1.0, atol=1e-6)
        assert np.all(arr["a"] != arr["b"])
        assert set(arr["ids"]) <= set(plan.p4.load_records("train").beatmap_id)
    assert run.train.digest(path) == ref["sha256"]
    assert run.train.plan_digest(run.exp.schedule.unpack(path)) == ref["digest"]
    for idx, stage in enumerate(["warm", "joint"]):
        folder = run.pool.ROOT / "A/A" / str(seed) / stage
        row = run.job.read(folder / "result.json")
        cfg = row["config"]
        assert cfg["offset"] + cfg["steps"] == ref["steps"][idx]
        assert abs(cfg["total_views"] - ref["views"][idx]) < 100
        model = run.exp.base.NoSV(cfg["arm"], seed, run.job.read(run.exp.base.moments.STATS))
        if not idx:
            assert run.job.rf.old.state_digest(model) == cfg["initial"]
        ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        assert run.job.rf.old.state_digest(model) == row["state"]
