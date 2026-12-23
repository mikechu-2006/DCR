#!/usr/bin/env python3
"""Validation-only width comparison for the local CNN, using the A training loop.

Widths 64 and 144 have their own checkpoints. Width 96 only reads the existing
baseline. Use --stage warm for 100k views, then --stage joint to reach 300k.
"""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_train as train  # noqa: E402
from dcr.cnn_history import CNNHistory, LocalBlock, LocalCNN  # noqa: E402


class WidthBlock(LocalBlock):
    def __init__(self, width, dilation):
        nn.Module.__init__(self)
        self.norm = nn.LayerNorm(width)
        self.temporal = nn.Conv1d(width, width, 3, dilation=dilation, padding=dilation)
        self.point = nn.Linear(width, width)


class WidthLocal(LocalCNN):
    """Use the original LocalCNN.forward and LocalBlock.forward without changes."""

    def __init__(self, width):
        nn.Module.__init__(self)
        self.conv1 = nn.Conv1d(20, 64, 5, padding=2)
        self.conv2 = nn.Conv1d(64, 64, 5, padding=2)
        self.conv3 = nn.Conv1d(64, width, 5, padding=2, stride=2)
        self.norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(
            WidthBlock(width, d) for d in (1, 2, 4, 8, 16, 32) * 2
        )
        self.head = nn.Linear(width, 1)


class WidthA(CNNHistory):
    def __init__(self, arm, seed, query_chunk=512, *, width):
        nn.Module.__init__(self)
        if arm != "A" or width not in (64, 96, 144):
            raise ValueError("Only local arm A and widths 64/96/144 are supported")
        self.arm, self.history = arm, None
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.local = WidthLocal(width)


def endpoint(args, ctx, stage):
    """Reuse the original width-96 result without writing to the baseline run."""
    _, _, seen, _, _, hashes = ctx
    relative = Path(str(args.seed)) / stage / "A"
    folder = args.run_dir / relative
    baseline = args.baseline_dir / relative / "final.pt"
    stop = int(seen.searchsorted(100000 if stage == "warm" else 300000))
    expected = dict(hashes, stage=stage, arm="A", seed=args.seed, stop=stop,
                    max_frames=args.max_frames, query_chunk=args.query_chunk,
                    precision="bf16" if args.device == "cuda" else "fp32")

    def load(path, width):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        config = ckpt["config"]
        bad = [k for k, v in expected.items() if config.get(k) != v]
        if bad or ckpt["step"] != stop or config.get("width", 96) != width:
            raise ValueError(f"Incompatible validation reference {path}, check {bad}, width and step")
        return dict(path=str(path), sha256=train.digest(path), val=ckpt["val"])

    result = dict(width=args.width, stage=stage, seed=args.seed, views=int(seen[stop]))
    if args.width == 96 or baseline.exists():
        result["baseline"] = load(baseline, 96)
    if args.width != 96:
        result["model"] = load(folder / "final.pt", args.width)
        if "baseline" in result:
            result["delta_nll"] = result["model"]["val"]["nll"] - result["baseline"]["val"]["nll"]
    folder.mkdir(parents=True, exist_ok=True)
    train.dump(folder / "width_val.json", result)
    print(json.dumps(result), flush=True)


def run(args):
    if args.stage not in ("warm", "joint", "all"):
        raise ValueError("This comparison has no test stage")
    if args.width == 96 and args.stage == "joint":
        # The reference has no training schedule in the exploration directory.
        # Read both existing endpoints, even if warm was not queried separately.
        args.stage = "all"
    args.arms = "A"
    args.baseline_dir = args.baseline_dir or args.run_dir.parent
    args.run_dir = args.run_dir / f"width{args.width}"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    original_stage = train.train_stage

    def stage_runner(opts, ctx, stage, arm, frozen=None):
        if stage not in ("warm", "joint") or arm != "A" or frozen is not None:
            raise ValueError("Expected an unfrozen local A training stage")
        if opts.width != 96:
            extra = dict(ctx[-1], width=opts.width, width_script_sha256=train.digest(__file__))
            original_stage(opts, (*ctx[:-1], extra), stage, arm)
        endpoint(opts, ctx, stage)

    # The canonical trainer has no model-factory parameter. Scope both bindings
    # to this invocation and leave its schedule, optimizer and resume code intact.
    with train.run_lock(args), \
            patch.object(train, "CNNHistory", partial(WidthA, width=args.width)), \
            patch.object(train, "train_stage", stage_runner):
        train.run(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=train.CACHE_DIR)
    ap.add_argument("--run-dir", type=Path, default=train.RUN_DIR / "explore")
    ap.add_argument("--baseline-dir", type=Path, help="Original A run, defaults to parent of --run-dir")
    ap.add_argument("--width", type=int, choices=(64, 96, 144), required=True)
    ap.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    ap.add_argument("--stage", choices=("warm", "joint", "all"), default="warm")
    ap.add_argument("--max-frames", type=int, default=480000)
    ap.add_argument("--query-chunk", type=int, default=512)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
