"""Replay Pool30 A validation scores before exporting unlabeled A995 chart predictions."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_combo92_export as held, cnn_sv35_pool30_train as pool  # noqa: E402

exp, train, job = pool.exp, pool.train, pool.job
ROOT = exp.p4.RUN_DIR / "period"
MASS_SHA = held.MASS_SHA
ARMS = ("A", "B", "C")


def folder(arm, seed):
    return (pool.ROOT if arm == "A" else ROOT) / arm / "A" / str(seed) / "joint"


def endpoint(arm, seed, stats):
    src = folder(arm, seed)
    result = job.read(src / "result.json")
    cfg = result["config"]
    ref = exp.p4.manifest()["plans"][str(seed)]
    schedule = ref["sha256"]
    views = ref["end"][1]
    if arm != "A":
        plan = job.read(ROOT / "plans" / arm / "plans.json")["plans"][str(seed)]
        schedule, views = plan["digest"], plan["views"][1]
        if cfg["period_rule"] != arm or plan["steps"] != [ref["warm"][0], ref["end"][0]]:
            raise ValueError(f"Wrong period schedule at {src}")
    expected = dict(
        seed=seed,
        arm="H60",
        stage="joint",
        target=30,
        variant_pool="A",
        objective="bt",
        ln_half=True,
        sigma_ms=0,
        scale=0.4,
        power=2,
        sv=False,
        od_input="head",
        stats=train.digest(exp.base.moments.STATS),
        pool_source=train.digest(pool.__file__),
        schedule=schedule,
        total_views=views,
        offset=ref["warm"][0],
        steps=ref["end"][0] - ref["warm"][0],
    )
    if not expected.items() <= cfg.items() or cfg.get("noise_floor", 0) or not job.check(src, cfg):
        raise ValueError(f"Unverified Pool30 A endpoint at {src}")
    ck = torch.load(src / "final.pt", map_location="cpu", weights_only=True)
    model = exp.base.NoSV("H60", seed, stats)
    model.load_state_dict(ck["model"])
    if ck["config"] != cfg or job.rf.old.state_digest(model) != result["state"]:
        raise ValueError(f"Checkpoint mismatch at {src}")
    return model.eval(), result["files"]


@torch.inference_mode()
def score(seed, arms):
    table = exp.p4.chart_table().sort_index()
    stats = job.read(exp.base.moments.STATS)
    if stats["protocol_sha256"] != train.digest(exp.p4.SPLIT_INFO) or stats["cache_sha256"] != train.digest(
        exp.p4.history.CACHE_DIR / "index.json"
    ):
        raise ValueError("Wrong A995 protocol or chart cache")
    scale = stats["scaler"]
    od = ((table.od - scale["mean"]) / scale["std"]).astype(np.float32).to_dict()
    cache = job.rf.old.Inputs(held.Heldout(table), od)
    val_ids = table.index[table.split == "val"].tolist()
    test_ids = table.index[table.split == "test"].tolist()
    for arm in arms:
        dest = ROOT / "predictions" / arm / str(seed)
        with job.lock(dest):
            model, files = endpoint(arm, seed, stats)
            model.to(job.DEVICE)
            previous = pd.read_csv(folder(arm, seed) / "val_scores.csv", float_precision="round_trip")
            np.testing.assert_array_equal(previous.beatmap_id, val_ids)
            np.testing.assert_array_equal(previous.n_frames, [cache.frames[i] for i in val_ids])
            valid = exp.predictions(model, cache, val_ids)
            np.testing.assert_array_equal(valid, previous[["score", "u"]].to_numpy())
            np.testing.assert_array_equal(valid[:, 1], 0)
            print(arm, seed, "exact validation replay", len(val_ids), flush=True)

            scores = exp.predictions(model, cache, test_ids)
            np.testing.assert_array_equal(scores[:, 1], 0)
            frame = pd.DataFrame(
                dict(beatmap_id=test_ids, score=scores[:, 0], n_frames=[cache.frames[i] for i in test_ids])
            )
            path = dest / "test_scores.csv"
            train.save_file(path, lambda tmp: frame.to_csv(tmp, index=False))
            train.dump(
                dest / "meta.json",
                dict(
                    arm=arm,
                    seed=seed,
                    checkpoint=files["final.pt"],
                    val=files["val_scores.csv"],
                    test=train.digest(path),
                    mass=MASS_SHA,
                    charts=len(test_ids),
                    source=train.digest(__file__),
                    runtime=job.runtime(),
                ),
            )
            print(arm, seed, "test inputs", len(test_ids), flush=True)
            del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("arms", nargs="+", choices=ARMS)
    args = parser.parse_args()
    os.umask(0o077)
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0] in (
        "3",
        "GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5",
    ):
        raise SystemExit("GPU 3 is reserved")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    score(args.seed, args.arms)
