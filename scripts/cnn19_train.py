"""Train the P4 local CNN on notes, timing and SV. No Kiai, OD or history."""
from __future__ import annotations

import argparse
from functools import partial
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_data as data, cnn_history_train as train  # noqa: E402
from dcr.cnn_history import CNNHistory, square_threshold  # noqa: E402
from scripts import cnn_history_pool_train as pool  # noqa: E402

CHANNELS = tuple(f"{group}_{lane}" for group in ("onset", "hold", "release") for lane in range(4)) + (
    "bpm", "beat_sin", "beat_cos", "bar_sin", "bar_cos", "sv", "sv_change")


class NotesTimingSV:
    """Keep the published A20 cache intact. Drop the last plane before device transfer."""

    def __init__(self, cache):
        if tuple(data._SPEC.names) != CHANNELS + ("kiai",):
            raise ValueError("Unexpected A20 layout")
        self.cache, self.frames = cache, cache.frames

    def batch(self, ids):
        x, _, p, lengths = self.cache.batch(ids)
        if x.size(1) != 20:
            raise ValueError("Expected the original 20-channel cache")
        return x[:, :19].contiguous(), None, p, lengths


class CNN19(CNNHistory):
    def __init__(self, arm, seed, query_chunk=256, *, scale):
        if arm != "A" or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Need a local model and positive finite square-root scale")
        super().__init__(arm, seed, query_chunk)
        old = self.local.conv1
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            self.local.conv1 = nn.Conv1d(19, 64, 5, padding=2)
            self.local.conv1.weight.copy_(old.weight[:, :19])
            self.local.conv1.bias.copy_(old.bias)
        self.scale = scale
        self.kind = f"p2_{scale:g}"

    def forward(self, x, hist, p, lengths, *, local_features=None, return_details=False):
        if hist is not None or local_features is not None or return_details or x.size(1) != 19:
            raise ValueError("Expected 19 input channels only")
        _, r = self.local(x, lengths)
        return square_threshold(r, p, delta=self.scale**2)[0]


def run(args):
    args.stage, args.arms, args.query_chunk = "warm", "A", 256
    args.run_dir = args.run_dir / f"p2_{args.scale:g}"
    args.run_dir.mkdir(exist_ok=True, parents=True)
    stage = train.train_stage

    def local_stage(options, ctx, name, arm):
        cache, plan, seen, device, val, hashes = ctx
        provenance = dict(hashes, input_channels=list(CHANNELS), training_scale=args.scale,
                          cnn19_sha256=train.digest(__file__), predict_sha256=train.digest(pool.__file__))
        inputs = NotesTimingSV(cache)
        if args.check_only:
            model = CNN19(arm, args.seed, scale=args.scale)
            ids = plan[0][0][:2]
            with torch.no_grad():
                scores = model(*inputs.batch(ids))
            if not torch.isfinite(scores).all():
                raise ValueError("Nonfinite scores")
            print("P4 preflight", args.seed, args.scale, len(val.ids), "validation charts",
                  sum(p.numel() for p in model.parameters()), "parameters")
            return
        stage(options, (inputs, plan, seen, device, val, provenance), name, arm)

    # Follow the pooling pilot's isolated entry point. Preserve archival trainer hashes.
    with (train.run_lock(args), patch.object(train, "CNNHistory", partial(CNN19, scale=args.scale)),
          patch.object(train, "train_stage", local_stage), patch.object(train, "predict", pool.predict)):
        train.run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=data.RUN_DIR / "cnn19")
    parser.add_argument("--cache-dir", type=Path, default=data.CACHE_DIR)
    parser.add_argument("--seed", type=int, required=True, choices=(0, 1, 2))
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--max-frames", type=int, default=480000)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.scale) or args.scale <= 0 or args.max_frames < 1:
        parser.error("Expected positive scale and frame budget")
    run(args)
