"""Verify both endpoints and replay validation before unlabeled 1x test export."""

from pathlib import Path
import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_htdt_train as run, cnn_sv35_combo92_export as held

ROOT, job, train, exp = run.ROOT, run.job, run.train, run.exp


def folder(root, arm, seed):
    return root / arm / "A" / str(seed) / "joint"


def verify(src, arm, seed):
    meta = job.read(run.PLAN / "plans.json")
    ref = meta["plans"][str(seed)]
    row = job.read(src / "result.json")
    warm = job.read(src.parent / "warm/result.json")
    info = run.p4.manifest()["plans"][str(seed)]
    assert ref["baseline"] == info["sha256"]
    assert warm["config"]["initial"] == run.pool.INITIAL[seed]
    assert (
        row["config"]["parent"] == warm["files"]["final.pt"]
        and row["config"]["parent_state"] == warm["state"]
    )
    for r, loc, stage, lo, hi, index in (
        (warm, src.parent / "warm", "warm", 0, ref["steps"][0], 0),
        (row, src, "joint", *ref["steps"], 1),
    ):
        c = r["config"]
        assert job.check(loc, c) and c == job.read(loc / "config.json")
        assert c["objective"] == "bt" and c["ln_half"] and not c["sigma_ms"] and c["scale"] == 0.4
        assert c["steps"] == hi - lo and c["offset"] == lo and c["stage"] == stage and c["seed"] == seed
        assert c["pool_source"] == train.digest(run.pool.__file__) and c["manifest"] == train.digest(
            run.p4.SPLIT_INFO
        )
        if arm == "B":
            assert c["schedule"] == ref["digest"] and c["htdt_source"] == train.digest(run.__file__)
            assert (
                c["htdt_manifest"] == train.digest(run.PLAN / "plans.json")
                and c["train_rows"] == meta["train"]
            )
            assert c["total_views"] == ref["views"][index]
        else:
            assert c["schedule"] == info["sha256"] and c["train_rows"] == meta["original"]
            assert c["total_views"] == info[("warm", "end")[index]][1]
    return row


@torch.inference_mode()
def export(seed):
    table = run.p4.chart_table().sort_index()
    stats = job.read(exp.base.moments.STATS)
    scaler = stats["scaler"]
    od = ((table.od - scaler["mean"]) / scaler["std"]).astype(np.float32).to_dict()
    inputs = job.rf.old.Inputs(held.Heldout(table), od)
    for arm, root in [("A", run.pool.ROOT), ("B", ROOT)]:
        src = folder(root, arm, seed)
        row = verify(src, arm, seed)
        assert row["config"]["stats"] == train.digest(exp.base.moments.STATS)
        ck = torch.load(src / "final.pt", map_location="cpu", weights_only=True)
        model = exp.base.NoSV("H60", seed, stats)
        model.load_state_dict(ck["model"])
        assert ck["config"] == row["config"] and job.rf.old.state_digest(model) == row["state"]
        model.to(job.DEVICE).eval()
        dest = ROOT / "predictions" / arm / str(seed)
        with job.lock(dest):
            for part in ("val", "test"):
                ids = table.index[table.split == part].tolist()
                scores = exp.predictions(model, inputs, ids)
                np.testing.assert_array_equal(scores[:, 1], 0)
                if part == "val":
                    previous = pd.read_csv(src / "val_scores.csv", float_precision="round_trip")
                    np.testing.assert_array_equal(previous.beatmap_id, ids)
                    np.testing.assert_array_equal(previous[["score", "u"]].to_numpy(), scores)
                    print("Exact replay", arm, seed, len(ids), flush=True)
                else:
                    f = dest / "test_scores.csv"
                    frame = pd.DataFrame(
                        dict(beatmap_id=ids, score=scores[:, 0], n_frames=[inputs.frames[k] for k in ids])
                    )
                    train.save_file(f, lambda p: frame.to_csv(p, index=False))
                    train.dump(
                        dest / "meta.json",
                        dict(
                            arm=arm,
                            seed=seed,
                            checkpoint=row["files"]["final.pt"],
                            val=row["files"]["val_scores.csv"],
                            test=train.digest(f),
                            mass=held.MASS_SHA,
                            source=train.digest(__file__),
                            runtime=job.runtime(),
                        ),
                    )
        del model


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("seed", type=int, choices=range(3))
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    export(cli.parse_args().seed)
