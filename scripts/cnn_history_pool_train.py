"""Matched local-A threshold experiments on CNN P4, training and validation only."""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_train as train  # noqa: E402
from dcr.cnn_history import CNNHistory, square_threshold  # noqa: E402


def aggregate(r, p, kind):
    x = r.float()
    mass = p.sum(1, keepdim=True)
    if kind == "mean":
        return (x * p).sum(1) / mass[:, 0]
    if kind == "lme0.3":
        return 0.3 * (torch.logsumexp(x / 0.3 + p.log(), 1) - mass[:, 0].log())
    if kind in ("p2_0.1", "p2_0.2", "p2_0.3"):
        return square_threshold(x, p, delta={"p2_0.1": .01, "p2_0.2": .04, "p2_0.3": .09}[kind])[0]
    if kind != "p1_0.01":
        raise ValueError(kind)
    with torch.no_grad():
        lo = x.masked_fill(p == 0, torch.inf).amin(1, keepdim=True) - 0.01
        hi = x.masked_fill(p == 0, -torch.inf).amax(1, keepdim=True)
        for _ in range(32):
            mid = (lo + hi) / 2
            low = (p * (x - mid).relu()).sum(1, keepdim=True) > 0.01 * mass
            lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
        score = (lo + hi) / 2
        w = p * (x > score)
        w = w / w.sum(1, keepdim=True)
    return score[:, 0] + ((x - x.detach()) * w).sum(1)


class PoolA(CNNHistory):
    def __init__(self, arm, seed, query_chunk, *, kind):
        if arm != "A":
            raise ValueError("Pooling pilots are local only")
        super().__init__(arm, seed, query_chunk)
        self.kind = kind

    def forward(self, x, hist, p, lengths, *, local_features=None, return_details=False):
        if local_features is not None or return_details:
            raise ValueError("Standard diagnostics assume the squared threshold")
        _, d = self.local(x, lengths)
        return aggregate(d, p, self.kind)


@torch.no_grad()
def predict(model, cache, dataset, device, max_frames, csv_path):
    model.eval()
    scores = {}
    for group in train.groups(dataset.ids, cache.frames, max_frames):
        d = train.forward(model, cache, group, device)
        scores.update(zip(group, d.tolist()))
    table = pd.DataFrame([(i, scores[i], cache.frames[i]) for i in dataset.ids],
                         columns=["beatmap_id", "score", "n_frames"])
    train.save_file(csv_path, lambda path: table.to_csv(path, index=False))
    return scores, dict(pool=model.kind)


def run(args):
    args.stage, args.arms = "warm", "A"
    baseline = args.run_dir.parent / str(args.seed) / "warm/A/final.pt"
    ref = torch.load(baseline, map_location="cpu", weights_only=True)
    args.run_dir = args.run_dir / f"train_{args.pool}"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    original = train.train_stage

    def pilot(opts, ctx, stage, arm):
        if stage != "warm" or arm != "A":
            raise ValueError("Only warm/A is compared")
        reference = dict(ctx[-1], seed=args.seed, precision="bf16" if args.device == "cuda" else "fp32",
                         max_frames=args.max_frames,
                         stage=stage, arm=arm, query_chunk=args.query_chunk)
        if any(ref["config"][k] != v for k, v in reference.items()):
            raise ValueError("Baseline has a different data or training protocol")
        extra = dict(ctx[-1], pool=args.pool, pool_script_sha256=train.digest(__file__),
                     reference_sha256=train.digest(baseline))
        original(opts, (*ctx[:-1], extra), stage, arm)
        folder = args.run_dir / str(args.seed) / "warm/A"
        model = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
        if model["step"] != ref["step"]:
            raise ValueError("Unmatched training schedules")
        stats = dict(pool=args.pool, views=int(ctx[2][model["step"]]), val=model["val"],
                     baseline=ref["val"], delta_nll=model["val"]["nll"] - ref["val"]["nll"])
        train.dump(folder / "pool_val.json", stats)
        print(stats, flush=True)

    # Reuse the immutable primary trainer and replace just the scalar readout and
    # threshold-specific diagnostics within this single-process training job.
    with (train.run_lock(args), patch.object(train, "train_stage", pilot),
          patch.object(train, "CNNHistory", partial(PoolA, kind=args.pool)),
          patch.object(train, "predict", predict)):
        train.run(args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=train.RUN_DIR / "explore")
    ap.add_argument("--cache-dir", type=Path, default=train.CACHE_DIR)
    ap.add_argument("--pool", choices=["mean", "lme0.3", "p1_0.01", "p2_0.2", "p2_0.3"], required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--max-frames", type=int, default=480000)
    ap.add_argument("--seed", choices=[0, 1, 2], type=int, default=0)
    ap.set_defaults(query_chunk=512)
    run(ap.parse_args())
