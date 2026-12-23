"""Unit checks and optional audit of the 15 local Factor50 train archives."""
import numpy as np
import pandas as pd
import pytest

from scripts import cnn_sv35_factor_plan as fp


def test_missing_chart_or_policy_retains_original():
    initial = np.array([0, 1])
    table = np.zeros((1, 2)), np.ones((1, 2)), np.array([[1, 1, 0]]), np.ones(1)
    policy = {(0, 1): (np.array([1.]), np.array([1., 0.1]))}
    for chart, pol in (([0, -1], policy), ([0, 1], {})):
        r, fallback = fp.draw(initial, None, np.zeros(2, int), np.array(chart), {}, table, pol)
        assert fallback and r is initial


def test_paired_sizes_folds_and_replay():
    rows = pd.DataFrame(dict(
        player_id=np.repeat(np.arange(4), 2),
        fold=np.repeat([0, 0, 1, 1], 2),
        beatmap_id=np.arange(8) + 100,
        chart=np.arange(8),
        loss=np.array([-3., -2., -4., -1., -5., -2., -3., -3.]),
    ))
    table = np.tile([0., 1., 0., 0., 0., 0., 0., 0.], (2, 1)), np.ones((2, 8)), np.ones((2, 8)), np.ones(2)
    pol = {(0, 1): (np.array([0.5]), np.array([1., 0.]))}
    groups = [list(np.arange(8).reshape(4, 2))] * 3
    base, proposal, stats = fp.paired(rows, groups, 1, table, pol)
    assert (stats == [3, 2]).all()
    for plain, draw in zip(base, proposal, strict=True):
        assert plain[0] == list(range(100, 108))
        assert set(draw[0]) == set(range(102, 108))
        np.testing.assert_array_equal(plain[4], draw[4])
        np.testing.assert_array_equal(draw[3][-2:], [1., 0.5])
    replay = fp.paired(rows, groups, 1, table, pol)[1]
    assert fp.train.plan_digest(proposal) == fp.train.plan_digest(replay)


@pytest.mark.skipif(not (fp.PLAN / "D/plans.json").exists(), reason="Requires generated Factor50 archives")
@pytest.mark.parametrize("seed", (1, 0, 2))
def test_anonymous_archives(seed):
    key = str(seed)
    prefix = fp.p4.manifest()["plans"][key]
    clean = fp.clean.manifest()["seeds"][key]
    l1 = fp.read(fp.L1_META)["plans"][key]
    meta = {k: fp.read(fp.PLAN / k / "plans.json") for k in fp.ARMS}
    refs = {k: m["plans"][key] for k, m in meta.items()}
    assert refs["A"]["parent"]["digest"] == refs["C30"]["baseline"] == prefix["sha256"]
    assert refs["B"]["parent"] == clean
    assert refs["C"]["parent"]["digest"] == refs["C30"]["digest"]
    assert refs["D"]["parent"]["digest"] == l1["digest"]
    for arm, ref in refs.items():
        assert meta[arm]["planner"] == fp.train.digest(fp.__file__)
        path = fp.PLAN / arm / f"{seed}.npz"
        assert fp.train.digest(path) == ref["sha256"]
        assert fp.train.plan_digest(fp.base.archive.unpack(path)) == ref["digest"]
        with np.load(path) as data:
            assert set(data.files) == {"ci", "pi", "ids", "a", "b", "y", "w"}
            assert np.all(data["pi"][ref["steps"]] == ref["views"])
            assert np.all(data["a"] != data["b"])
            assert np.isin(data["y"], [0., 0.5, 1.]).all()
            assert np.all(data["w"] > 0)
            np.testing.assert_allclose(np.add.reduceat(data["w"].astype(float), data["pi"][:-1]), 1., atol=1e-6)
    for plain, oracle in (("A", "C"), ("B", "D")):
        assert refs[oracle]["baseline"] == refs[plain]["digest"]
        assert refs[oracle]["fallback"] <= refs[oracle]["shared"] <= refs[oracle]["slots"]
        with np.load(fp.PLAN / plain / f"{seed}.npz") as a, np.load(fp.PLAN / oracle / f"{seed}.npz") as b:
            for field in ("pi", "w"):
                np.testing.assert_array_equal(a[field], b[field])
