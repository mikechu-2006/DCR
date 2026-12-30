"""Deterministic checks for Beat Saber development rows and record weights."""

import hashlib
import json
import zipfile

import numpy as np
import pytest

from dcr import beatsaber_pairs as bs


def test_preserve_full_partition_and_merge_transitively():
    boards = {str(i): f"h{i // 2}" for i in range(40)}
    users, sides, _ = bs._partitions(29, boards, boards)
    ix = [np.flatnonzero(sides == i)[0] for i in range(3)]
    a, b, c = ix
    merged = {str(a): "x", str(b): "x", str(b + 1): "y", str(c): "y"}
    u, f, group = bs._partitions(29, boards, merged)
    np.testing.assert_array_equal(u, users)
    assert len(set(group[ix])) == 1
    np.testing.assert_array_equal(f[ix], 2)
    assert np.count_nonzero(f >= 0) == len(merged)


def test_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "scores.zip"
    charts = [dict(Id=str(i), Hash=f"h{i}", ModeName="Standard") for i in range(20)]
    day180 = 180 * 86400
    scores = [
        dict(
            LeaderboardId=chart["Id"],
            Modifiers=mod,
            PlayerId=f"user-{i}",
            Accuracy=score,
            Timepost=time,
        )
        for i in range(20)
        for chart in charts
        for time, mod, score in [
            (day180 - 1, "", 0.9),
            (day180 - 2, "", 0.2),
            (day180 - 1, "FS", 0.99),
            (day180, "", 0.8),
        ]
    ]
    data = dict(Maps=charts, Players=[], Scores=scores)
    with zipfile.ZipFile(path, "w") as f:
        f.writestr("snapshot.json", json.dumps(data))
    families = {m["Id"]: m["Hash"] for m in charts}
    with pytest.raises(ValueError, match="snapshot"):
        bs.prepare(path, families, tmp_path)
    monkeypatch.setattr(bs, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    out = tmp_path / "pilot"
    summary = bs.prepare(path, families, out)
    assert summary["train"]["records"] == 14 * 14 * 2
    assert summary["val"]["records"] == 3 * 3 * 2
    assert (out / "summary.json").is_file() and not (out / "test.npz").exists()
    with pytest.raises(ValueError):
        bs.load_pairs(out, "test")
    with np.load(out / "train.npz") as f:
        assert set(f.files) == {"index", "acc", "boards", "offsets", "families"}
        assert set(f["acc"]) == {0.8, 0.9}
    train = bs.load_pairs(out, "train")
    val = bs.load_pairs(out, "val")
    assert set(train.families).isdisjoint(val.families)
    assert set(train.boards).isdisjoint(val.boards)
    with pytest.raises(ValueError):
        train.evaluate(None, None)
    # No validation coverage is valid for an engineering-only input subset.
    subset = {b: families[b] for b in train.boards}
    assert bs.prepare(path, subset, out)["val"]["pairs"] == 0
    with pytest.raises(ValueError, match="comparable"):
        bs.load_pairs(out, "val")


def test_record_sampling_and_labels():
    table = bs.Pairs(
        "train",
        list("abcdef"),
        np.arange(6),
        np.array([0, 2, 6]),
        np.arange(6),
        np.array([1, 1, 0.8, 0.75, 0.6, 0.3]),
    )
    i, j, y = table.sample(np.random.default_rng(13), 100000)
    assert (i != j).all()
    assert ((i < 2) == (j < 2)).all()
    np.testing.assert_allclose(np.bincount(i) / len(i), 1 / 6, atol=0.005)
    np.testing.assert_allclose(np.bincount(j) / len(j), 1 / 6, atol=0.005)
    np.testing.assert_array_equal(y, np.where(i < 2, 0.5, i < j))
    metrics = bs.Pairs(**{**vars(table), "split": "val"}).evaluate(
        [0, 0, 3, 2, 1, 0], np.zeros(6)
    )
    assert metrics["ties"] == 1
    assert metrics["acc_record"] == pytest.approx(1 / 3)


def test_oof_validation_and_spearman():
    n = 20
    table = bs.Pairs(
        "val",
        [str(i) for i in range(n)],
        np.arange(n) // 2,
        np.array([0, n, 2 * n, 3 * n]),
        np.tile(np.arange(n), 3),
        np.tile(np.linspace(1, 0.5, n), 3),
    )
    d = np.arange(n)
    u = np.zeros(n)
    correct = table.evaluate(d, u)
    assert correct["acc_record"] == 1
    assert correct["spearman_lw"] == 1
    assert correct["oof_weight_share"] == 1
    assert correct["nll"] < 0.01
    assert table.evaluate(-d, u)["spearman_lw"] == -1
    flat = table.evaluate(u, u)
    assert flat["spearman_lw"] is None
    assert flat["nll"] == pytest.approx(np.log(2))
    table.families[:] = 0
    tiny = table.evaluate(d, u)
    assert tiny["nll"] is None and tiny["oof_weight_share"] == 0
    with pytest.raises(ValueError, match="vectors"):
        table.evaluate(d[1:], u)
