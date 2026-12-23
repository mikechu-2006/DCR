"""Reproduce the designated validation run and substitute the second seed-2 run for sensitivity."""

import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_eval as ev, cnn_sv35_factor_queue as q
from scripts import cnn_sv35_factor_train as tr
from threadpoolctl import threadpool_limits

root = ev.ROOT
other = root / "replica84"


def read(p):
    return json.loads(p.read_text())


def check_parent(base, seed):
    folder = base / "C30/A" / str(seed)
    previous = None
    for stage in ("warm", "joint"):
        data = read(folder / stage / "result.json")
        cfg = data["config"]
        assert cfg == read(folder / stage / "config.json")
        assert (
            cfg["schedule"]
            == read(root / "plans/C30/plans.json")["plans"][str(seed)]["digest"]
        )
        assert cfg["seed"] == seed and cfg["objective"] == "bt" and cfg["ln_half"]
        for f, h in data["files"].items():
            assert q.digest(folder / stage / f) == h
        if previous:
            assert cfg["parent"] == previous["files"]["final.pt"]
            assert cfg["parent_state"] == previous["state"]
        previous = data


def main():
    os.umask(0o077)
    official = read(root / "validation.json")
    main_log = read(root / "logs/main/all.verified.json")
    second_log = read(root / "logs/second/host.verified.json")
    seeds = [0, 1, 2]
    files, proof, missing = ev.endpoints(seeds, False)
    assert not missing and len(proof) == 36 and proof == official["proof"]
    for name, row in proof.items():
        log = (second_log if row["seed"] == 2 else main_log)[name]
        assert log["files"]["final.pt"] == row["checkpoint"]
        assert log["files"]["val_scores.csv"] == row["val"]
    for s in seeds:
        check_parent(root, s)
    check_parent(other, 2)
    with (
        patch.object(q, "OUT", other),
        patch.dict(q.PARENTS, C="factor50/replica84/C30/A"),
        patch.object(
            tr, "parent_folder", lambda a, s: q.BASE / q.PARENTS[a] / str(s) / "joint"
        ),
    ):
        replacements, extra, missing = ev.endpoints([2], False)
    assert not missing and len(extra) == 12
    for name, row in extra.items():
        assert main_log[name]["files"]["final.pt"] == row["checkpoint"]
        assert main_log[name]["files"]["val_scores.csv"] == row["val"]
        assert row["schedule"] == proof[name]["schedule"]
    print("All 36 primary + 12 sensitivity endpoints and four C30 models verified")
    frames = ev.p4.ChartCache().frames
    for mode in ("full", "dan"):
        score = ev.evaluate(mode, frames, files, proof, official["sources"], seeds)
        assert json.loads(json.dumps(score)) == official[mode]
        print("Reproduced", mode)
    for key, others in replacements.items():
        files[key].update(others)
    proof.update(extra)
    result = dict(
        split="val",
        seeds=seeds,
        proof=proof,
        reference=q.digest(root / "validation.json"),
    )
    cached = ev.cached_fit

    def branch(ds, folds, scores, path, sources, digest):
        if ".2." in path.name:
            path = other / "validation_cache" / path.name
        return cached(ds, folds, scores, path, sources, digest)

    with patch.object(ev, "cached_fit", branch):
        for mode in ("full", "dan"):
            result[mode] = ev.evaluate(
                mode, frames, files, proof, official["sources"], seeds
            )
    ev.train.dump(other / "validation.all84.json", result)
    print("All-84 sensitivity complete")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
