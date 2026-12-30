"""Extend seed zero by 600k fresh record-weighted pairs, preserving its exact 300k prefix."""

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.beatsaber_pairs import load_pairs
from scripts.beatsaber_njs_prepare import digest, PILOT

SOURCE = PILOT.parent / "njs300k"
DEST = PILOT.parent / "njs192_900k"


def extend(table, prefix):
    rng = np.random.default_rng(0)
    original = table.sample(rng, 300000)
    fresh = table.sample(rng, 600000)
    for k, v in zip(("i", "j", "y"), original):
        np.testing.assert_array_equal(prefix[k], v)
    return [np.concatenate([x, y]) for x, y in zip(original, fresh)]


def build():
    os.umask(0o077)
    parent = SOURCE / "manifest.json"
    if (
        digest(parent)
        != "33ad2fe1ca43969b48644cf1e993fc38be72dc9f8ff2b392e1640673a8c7b070"
    ):
        raise ValueError("Wrong baseline")
    config = json.loads(parent.read_text())
    if digest(PILOT / "train.npz") != config["train_sha256"]:
        raise ValueError("Training data changed")
    if (DEST / "manifest.json").exists():
        raise FileExistsError(DEST)
    events = DEST / "phase_events.npz"
    phase_hash = digest(events)
    if phase_hash != "dd44f543e65fba5df5f038dfe0c2752b91741b1d7b469b82ba593604c15f7bf5":
        raise ValueError("Unexpected event cache")
    table = load_pairs(PILOT, "train")
    with np.load(SOURCE / "draws_0.npz") as prefix:
        i, j, y = extend(table, prefix)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        stage = Path(tmp)
        for name in ["njs.npy", "charts.npz"]:
            shutil.copyfile(SOURCE / name, stage / name)
            if digest(stage / name) != config["files"][name]:
                raise ValueError(name)
        np.savez_compressed(
            stage / "draws_0.npz", i=i, j=j, y=y, seed=0, n_train=config["n_train"]
        )
        files = {f.name: digest(f) for f in stage.iterdir()}
        files[events.name] = phase_hash
        config.update(
            files=files,
            pairs=900000,
            seeds=[0],
            phase_ms=20,
            baseline_manifest_sha256=digest(parent),
            prefix_pairs=300000,
        )
        for f in sorted(stage.iterdir()):
            f.replace(DEST / f.name)
        (stage / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")
        (stage / "manifest.json").replace(DEST / "manifest.json")
    print(
        "manifest",
        digest(DEST / "manifest.json"),
        "pairs",
        len(i),
        "endpoints P10/50/90",
        np.quantile(np.bincount(np.r_[i, j]), [0.1, 0.5, 0.9]),
    )


if __name__ == "__main__":
    build()
