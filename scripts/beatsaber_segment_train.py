"""Use the frozen seed-0 900k loop with segment draws and the original whole-chart validation."""

import argparse
import fcntl
import os
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.beatsaber_segment import SegmentCharts
from scripts import beatsaber_njs192_train as base

MODEL = "H60-NJS-both-stem192-phase-segment20"
MANIFEST = "1710f2c8cfa1003d0642059a171d6e281c5135790cdcbc7b5a9551a84f1b2ff0"
SOURCES = base.SOURCES + (
    "dcr/beatsaber_segment.py",
    "scripts/beatsaber_segment_train.py",
)


def inputs(path, device):
    if base.digest(path / "manifest.json") != MANIFEST:
        raise ValueError("Wrong segment experiment")
    meta = base.verify(path)
    for k in ("phase_events.npz", "segments.npz"):
        if base.digest(path / k) != meta["files"][k]:
            raise ValueError(k)
    charts = SegmentCharts(path, device, meta["n_train"])
    if len(charts.parents) != meta["n_segments"]:
        raise ValueError("Wrong segment count")
    return meta, charts


def train(args):
    os.umask(0o077)
    args.out.mkdir(exist_ok=True, parents=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires BF16")
    with (args.out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta, charts = inputs(args.data, device)
        # The frozen loop uses n_train to locate the validation charts. Only the
        # draw reader needs a different upper bound, since it reads segment IDs.
        original = base.read_plan, base.MODEL, base.SOURCES

        def read_segments(data, meta, seed):
            return original[0](data, dict(meta, n_train=meta["n_segments"]), seed)

        try:
            base.read_plan, base.MODEL, base.SOURCES = read_segments, MODEL, SOURCES
            return base.train_seed(args, meta, charts, 0)
        finally:
            base.read_plan, base.MODEL, base.SOURCES = original


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("worker"))
    p.add_argument("--out", type=Path, default=Path("run"))
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--pause-file", type=Path)
    p.set_defaults(lr=0.0005, frames=128000, batch=16)
    train(p.parse_args())
