import hashlib
import json

import numpy as np
import pytest

from scripts import beatsaber_njs_prepare as prep


def package(root, speed, chart=None, *, v4=False):
    if v4:
        meta = {
            "audio": {"audioDataFilename": "AudioData.dat"},
            "difficultyBeatmaps": [
                dict(
                    characteristic="Standard",
                    difficulty="Hard",
                    beatmapDataFilename="Hard.dat",
                    noteJumpMovementSpeed=speed,
                )
            ],
        }
    else:
        meta = {
            "_difficultyBeatmapSets": [
                {
                    "_beatmapCharacteristicName": "Standard",
                    "_difficultyBeatmaps": [
                        dict(
                            _difficulty="Hard",
                            _beatmapFilename="Hard.dat",
                            _noteJumpMovementSpeed=speed,
                        )
                    ],
                }
            ]
        }
    files = {"info.dat": json.dumps(meta).encode()}
    if v4:
        files["audiodata.dat"] = b"{}"
    files["hard.dat"] = json.dumps(chart or {}).encode()
    h = hashlib.sha1(b"".join(files.values())).hexdigest()
    folder = root / h
    folder.mkdir()
    for name, content in files.items():
        (folder / name).write_bytes(content)
    return h


def test_shared_draws_train_only_scaling_and_pilot_order(tmp_path, monkeypatch):
    a = package(tmp_path, 12)
    b = package(tmp_path, 16)
    v = package(tmp_path, 24, {"njsEvents": []}, v4=True)
    maps = {a: {"a": "Hard"}, b: {"b": "Hard"}, v: {"v": "Hard"}}
    pilot = tmp_path / "pilot"
    (pilot / "worker").mkdir(parents=True)
    np.savez(
        pilot / "train.npz",
        boards=["b", "a"],
        families=[b, a],
        offsets=[0, 2],
        index=np.array([0, 1], dtype=np.int32),
        acc=[0.8, 0.9],
    )
    np.savez(pilot / "val.npz", boards=["v"], families=[v])
    np.savez(pilot / "worker/charts.npz", length=[100, 200, 300])
    pins = {name: prep.digest(pilot / name) for name in prep.PINNED}
    monkeypatch.setattr(prep, "PILOT", pilot)
    monkeypatch.setattr(prep, "PINNED", pins)
    monkeypatch.setattr(prep, "ROOT", tmp_path)
    monkeypatch.setattr(prep, "catalog", lambda dump: maps)
    out = tmp_path / "out"
    m = prep.build(None, out, 64)
    assert json.loads((out / "manifest.json").read_text()) == m
    assert m["njs_mean"] == 14 and m["njs_std"] == 2
    assert m["n_train"] == 2 and m["n_val"] == 1 and m["pairs"] == 64
    assert m["seeds"] == [0, 1, 2] and m["val_sha256"] == pins["val.npz"]
    assert set(m["files"]) == {
        "charts.npz",
        "njs.npy",
        "draws_0.npz",
        "draws_1.npz",
        "draws_2.npz",
    }
    assert {p.name for p in out.iterdir()} == set(m["files"]) | {"manifest.json"}
    for name, sha in m["files"].items():
        assert prep.digest(out / name) == sha
    assert m["files"]["charts.npz"] == pins["worker/charts.npz"]
    njs = np.load(out / "njs.npy")
    assert njs.dtype == np.float32
    np.testing.assert_array_equal(njs, [1, -1, 5])
    train = prep.load_pairs(pilot, "train")
    for seed in m["seeds"]:
        with np.load(out / f"draws_{seed}.npz") as plan:
            assert set(plan.files) == {"i", "j", "y", "seed", "n_train"}
            assert plan["seed"] == seed and plan["n_train"] == 2
            samples = train.sample(np.random.default_rng(seed), 64)
            for name, expected in zip(("i", "j", "y"), samples):
                np.testing.assert_array_equal(plan[name], expected, strict=True)
    with pytest.raises(FileExistsError):
        prep.build(None, out, 64)
    (pilot / "train.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen pilot"):
        prep.build(None, tmp_path / "changed", 64)


def test_rejects_wrong_or_modified_package(tmp_path):
    h = package(tmp_path, 17)
    maps = {h: {"board": "Hard"}}
    with pytest.raises(ValueError, match="disagree"):
        prep.ordered_njs(tmp_path, maps, ["board"], ["wrong"])
    (tmp_path / h / "hard.dat").write_bytes(b"{} ")
    with pytest.raises(ValueError, match="hash mismatch"):
        prep.ordered_njs(tmp_path, maps, ["board"], [h])


@pytest.mark.parametrize(
    "speed,chart,reason",
    [
        (0, {}, "invalid NJS"),
        (None, {}, "invalid NJS"),
        (18, {"njsEvents": [{"b": 1, "i": 0}]}, "Variable NJS"),
        (18, {"customData": {"noteJumpMovementSpeed": 17}}, "per-object NJS"),
    ],
)
def test_rejects_invalid_or_variable_njs(tmp_path, speed, chart, reason):
    h = package(tmp_path, speed, chart)
    with pytest.raises(ValueError, match=reason):
        prep.package_njs(tmp_path / h, {"Hard"})
