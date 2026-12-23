#!/usr/bin/env python3
"""Time matched train-only CNN history updates, then discard the weights."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history import CNNHistory  # noqa: E402
from dcr.cnn_history_data import (  # noqa: E402
    CACHE_DIR, RUN_DIR, SPLIT, ChartCache, load_records, sample_plan,
)
from dcr.cnn_history_train import dump, optimizer_for, plan_digest, train_step  # noqa: E402


class MeteredCache(ChartCache):
    """Count actual microbatches, including score-gradient replay."""

    def reset(self):
        self.charts = self.frames_read = self.padded = self.batches = 0

    def batch(self, ids):
        data = super().batch(ids)
        self.batches += 1
        self.charts += len(ids)
        self.frames_read += sum(self.frames[i] for i in ids)
        self.padded += len(ids) * data[0].size(2)
        return data


def longest_pair(records, frames):
    """Use an observed comparison with a second chart close to 90 seconds."""
    train = records[records.split == "train"]
    longest = max(map(int, train.beatmap_id.unique()), key=frames.get)
    losses = train[train.beatmap_id == longest].set_index("player_id").loss
    same = train[train.player_id.isin(losses.index) & (train.beatmap_id != longest)]
    if same.empty:
        raise ValueError(f"Longest chart {longest} has no training comparison")
    other = same.loc[(same.beatmap_id.map(frames) - 9000).abs().idxmin()]
    target = (np.sign(other.loss - losses.loc[other.player_id]) + 1) / 2
    return ([longest, int(other.beatmap_id)], np.array([0]), np.array([1]),
            np.array([target], np.float32), np.ones(1, np.float32))


def benchmark(arm, args, cache, plan, longest):
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    model = CNNHistory(arm, seed=0, query_chunk=args.query_chunk).to(device)
    optimizer = optimizer_for(model, "joint")

    def measure(items):
        cache.reset()
        times, losses, norms = [], [], []
        if gpu:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        for item in items:
            start = time.perf_counter()
            loss, norm = train_step(model, optimizer, cache, item, device, args.max_frames)
            if gpu:
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - start)
            if not np.isfinite([loss, norm]).all():
                raise FloatingPointError(f"{arm} step {len(times)}: loss={loss}, grad norm={norm}")
            losses.append(loss)
            norms.append(norm)
        frames = sum(cache.frames[i] for item in items for i in item[0])
        views = sum(len(item[3]) for item in items)
        return dict(steps=len(items), seconds=sum(times), seconds_per_step=np.mean(times),
                    p50_seconds=float(np.median(times)), p95_seconds=float(np.percentile(times, 95)),
                    peak_gib=torch.cuda.max_memory_allocated(device) / 2**30 if gpu else None,
                    frames=frames, frames_per_second=frames / sum(times),
                    views=views, views_per_second=views / sum(times),
                    microbatch_forwards=cache.batches, chart_forwards=cache.charts,
                    extra_replay_frames=cache.frames_read - frames,
                    padding_fraction=1 - cache.frames_read / cache.padded,
                    mean_loss=float(np.mean(losses)), max_grad_norm=max(norms))

    if args.warmup:
        measure(plan[:args.warmup])
    stats = measure(plan[args.warmup:])
    print(f"{arm} measured {stats}", flush=True)
    stress = measure([longest])
    print(f"{arm} longest {stress}", flush=True)
    return {"measured": stats, "longest": stress}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default=str(CACHE_DIR))
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--arms", default="ABCDE")
    parser.add_argument("--max-frames", type=int, default=480000)
    parser.add_argument("--query-chunk", type=int, default=512)
    args = parser.parse_args()
    if args.warmup < 0 or min(args.steps, args.max_frames, args.query_chunk) < 1:
        parser.error("Invalid warmup, step count, frame budget, or query chunk")
    if not args.arms or set(args.arms) - set("ABCDE") or len(set(args.arms)) != len(args.arms):
        parser.error("--arms must contain distinct letters from ABCDE")
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    cache = MeteredCache(args.cache_dir)
    records = load_records()
    from dcr.cnn_history_train import digest
    if cache.index["split_sha256"] != digest(SPLIT) or set(cache.ids) != set(records.beatmap_id):
        raise ValueError("Benchmark needs a cache built on the CNN P4 split")
    n = args.warmup + args.steps
    plan = sample_plan(records, 0, budget=max(10000, 60 * n))[:n]
    longest = longest_pair(records, cache.frames)
    result = dict(config={**vars(args), "run_dir": str(args.run_dir)}, seed=0,
                  torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(device) if gpu else None,
                  autocast="bfloat16" if gpu else None, plan_sha256=plan_digest(plan),
                  longest_ids=longest[0], longest_frames=[cache.frames[i] for i in longest[0]],
                  arms={})
    print(result, flush=True)
    for arm in args.arms:
        result["arms"][arm] = benchmark(arm, args, cache, plan, longest)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    dump(args.run_dir / "benchmark.json", result)


if __name__ == "__main__":
    main()
