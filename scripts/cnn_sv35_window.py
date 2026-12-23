"""SV35 window sweep. Share the archived S start, draw sequence and optimizer with H60."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import cnn_sv35_train as base  # noqa: E402

rf, train = base.rf, base.train
OUTPUT = base.p4.RUN_DIR / "window"
RADII = {"H5": 1, "H16": 271, "H60": 1371, "H120": 2871}
NEW = ("H16", "H120")


def set_radius(model, label):
    if model.attention is None or model.attention.use_raw:
        raise ValueError("This experiment requires an H attention block")
    model.arm = label
    model.radius = model.attention.radius = RADII[label]
    if model.field != 517 + 4 * RADII[label]:
        raise ValueError("Unexpected receptive field")
    return model


def paired(ctx, arm):
    if arm not in NEW:
        raise ValueError(arm)
    model, cfg = base.initialize(ctx, "H60", "joint")
    path = base.OUTPUT / str(cfg["seed"]) / "H60"
    _, reference = rf.load_checkpoint(path, cfg)
    initial = rf.old.state_digest(model)
    set_radius(model, arm)
    if (
        initial != rf.old.state_digest(model)
        or cfg["parameters"] != 578274
        or cfg["warm_od_slope"] != model.od_slope.item()
    ):
        raise ValueError("Only the attention mask may change at initialization")
    return model, dict(
        cfg,
        arm=arm,
        field=model.field,
        radius=model.radius,
        paired_h60=reference["checkpoint_sha256"],
        paired_init_sha256=initial,
        window_sha256=train.digest(__file__),
    )


def runtime():
    return dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
    )


def train_arm(ctx, arm, folder, device):
    model, cfg = paired(ctx, arm)
    settings = SimpleNamespace(SCHEDULES=base.schedules())
    with (
        patch.object(rf, "data", settings),
        patch.object(rf, "initialize", return_value=(model, cfg)),
    ):
        rf.fit(folder, ctx, arm, "joint", device)
    state, row = rf.load_checkpoint(folder, cfg)
    model.load_state_dict(state)
    if model.local.conv1.weight[:, 12:].count_nonzero():
        raise ValueError("SV or OD leaked through the local stem")
    if (
        row["probes"][0]["views"] != settings.SCHEDULES[cfg["seed"]][0][1]
        or abs(row["probes"][0]["loss"] - cfg["warm_loss"]) > 1e-6
        or row["probes"][-1]["views"] != cfg["views"]
    ):
        raise ValueError("Invalid warm start or endpoint")
    # Export final scores only. Test outcomes are not read by this process.
    with patch.object(base, "initialize", return_value=(model, cfg)):
        base.export_test(ctx, folder, arm, device)


@torch.inference_mode()
def replay(ctx, folder, device):
    """Freeze every H60 parameter. Replay the native window before changing masks."""
    cache, val = ctx[:2]
    model, cfg = base.initialize(ctx, "H60", "joint")
    path = base.OUTPUT / str(cfg["seed"]) / "H60"
    state, row = rf.load_checkpoint(path, cfg)
    model.load_state_dict(state)
    model.to(device).eval()
    original = (
        pd.read_csv(path / "val_scores.csv", index_col=0, float_precision="round_trip")
        .loc[val.ids, "score"]
        .to_numpy()
    )
    meta = dict(
        seed=cfg["seed"],
        h60_sha256=row["checkpoint_sha256"],
        script=train.digest(__file__),
        runtime=runtime(),
        split="val",
        results={},
    )
    for label in ("H60", "H5", "H16", "H120"):
        set_radius(model, label)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        scores = rf.predict(model, cache, val.ids, device)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        values = val.vector(scores)
        if label == "H60" and not np.array_equal(values, original):
            raise ValueError(
                f"H60 replay mismatch, max diff {np.max(np.abs(values - original))}"
            )
        table = pd.DataFrame(
            dict(
                beatmap_id=val.ids,
                score=values,
                n_frames=[cache.frames[i] for i in val.ids],
            )
        )
        out = folder / f"{label}.csv"
        train.save_file(out, lambda p: table.to_csv(p, index=False))
        check = dict(
            seconds=elapsed,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            radius=model.radius,
            field=model.field,
            sha256=train.digest(out),
            frozen=val.evaluate(scores, beta=row["validation"]["beta"]),
            adjusted=val.evaluate(scores),
        )
        print("Replay", cfg["seed"], label, check, flush=True)
        meta["results"][label] = check
    train.dump(folder / "replay.json", meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("replay", *NEW), required=True)
    parser.add_argument("--seed", type=int, choices=range(3), required=True)
    args = parser.parse_args()
    os.umask(0o077)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    folder = OUTPUT / str(args.seed) / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(runtime(), flush=True)
        ctx = base.prepare(args.seed)
        if args.arm == "replay":
            replay(ctx, folder, device)
        else:
            train_arm(ctx, args.arm, folder, device)


if __name__ == "__main__":
    main()
