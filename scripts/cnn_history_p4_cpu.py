"""Validation-only 5 Hz P4 pooling pilot with a small CPU-friendly local CNN.

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -B scripts/cnn_history_p4_cpu.py
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_data as data  # noqa: E402
from dcr import cnn_history_train as train  # noqa: E402
from dcr.cnn_history_eval import EvalSet, paired_contrast  # noqa: E402
from scripts.cnn_history_pool_train import aggregate  # noqa: E402

POOLS = ("p2_0.1", "p2_0.2", "p2_0.3", "p1_0.01")
DEVICE = torch.device("cpu")
MAX_BINS = 65536


class Binned:
    """Only materialize the charts in the paired training plan or validation set."""

    def __init__(self, cache, ids):
        self.features = {}
        self.frames = {i: (cache.frames[i] + 19) // 20 for i in ids}
        for batch in train.groups(sorted(ids), cache.frames, 150000):
            _, h, p, _ = cache.batch(batch)
            # The 12 raw channels are four press/hold/release triples. Keep
            # event counts and occupancy fraction. Preserve the scoring grid's
            # onset mass, which uses the original nearest-frame convention.
            x = h.unflatten(-1, (-1, 20)).sum(-1)
            x[:, 1::3] /= 20.
            p = p.unflatten(-1, (-1, 10)).sum(-1)
            for j, bid in enumerate(batch):
                n = self.frames[bid]
                if p[j].sum().item() != cache.notes[bid] or p[j, n:].any():
                    raise ValueError(f"Onset mismatch for {bid}")
                self.features[bid] = (x[j, :, :n].clone(), p[j, :n].clone())

    def batch(self, ids):
        lengths = [self.frames[i] for i in ids]
        x = torch.zeros(len(ids), 12, max(lengths))
        p = torch.zeros(len(ids), max(lengths))
        for j, (bid, n) in enumerate(zip(ids, lengths)):
            x[j, :, :n], p[j, :n] = self.features[bid]
        return x, None, p, torch.tensor(lengths)


class Compact(nn.Module):
    history = None

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv1d(12 if d == 1 else 16, 16, 5,
                                              padding=2*d, dilation=d) for d in (1, 2, 3))
        self.head = nn.Conv1d(16, 1, 1)
        self.pool = POOLS[0]

    def local(self, x, lengths):
        valid = torch.arange(x.size(-1))[None, None, :] < lengths[:, None, None]
        x = x * valid
        for layer in self.layers:
            x = F.gelu(layer(x)) * valid
        return (self.head(x) * valid).squeeze(1)

    def forward(self, x, hist, p, lengths, *, local_features=None, return_details=False):
        if local_features is not None or return_details:
            raise ValueError("This pilot supports only trainable local scores")
        return aggregate(self.local(x, lengths), p, self.pool)


@torch.no_grad()
def evaluate(model, cache, val, pools, outfile):
    model.eval()
    scores = {name: {} for name in pools}
    for ids in train.groups(val.ids, cache.frames, MAX_BINS):
        x, _, p, lengths = cache.batch(ids)
        r = model.local(x, lengths)
        for name in pools:
            scores[name].update(zip(ids, aggregate(r, p, name).tolist()))
    frame = pd.DataFrame(scores).loc[val.ids]
    train.save_file(outfile, lambda path: frame.to_csv(path, index_label="beatmap_id"))
    stats = {name: val.evaluate(score) for name, score in scores.items()}
    loss = val.losses(val.vector(scores[model.pool]), stats[model.pool]["beta"])
    return stats, loss


def run(args):
    started = time.perf_counter()
    torch.manual_seed(args.seed)
    base = Compact()
    rows = data.load_records()
    rows = rows[rows.split.isin(["train", "val"])]
    val = EvalSet(rows, "val")
    plan = data.sample_plan(rows, args.seed, budget=args.budget)
    sampled = {bid for item in plan for bid in item[0]}
    if not sampled <= set(rows.loc[rows.split == "train", "beatmap_id"]):
        raise ValueError("Training sample includes a held-out chart")
    source = data.ChartCache(data.CACHE_DIR)
    if (source.index["split_sha256"] != train.digest(data.SPLIT)
            or source.index["manifest_sha256"] != train.digest(data.MANIFEST)):
        raise ValueError("Stale P4 cache")
    short = np.array([source.frames[bid] <= 12000 for bid in val.ids])
    short_pairs = short[val.ia] & short[val.ib]
    out = data.RUN_DIR / "cpu_pilot" / f"budget_{args.budget}" / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    info = dict(seed=args.seed, budget=args.budget, steps=len(plan),
                views=sum(len(it[1]) for it in plan), train_charts=len(sampled),
                coverage=val.coverage, parameters=sum(p.numel() for p in base.parameters()),
                pools=args.pools, split_sha256=train.digest(data.SPLIT), script_sha256=train.digest(__file__),
                cache_sha256=train.digest(data.CACHE_DIR / "index.json"), schedule_sha256=train.plan_digest(plan),
                torch_version=torch.__version__, threads=torch.get_num_threads(), results={})
    print(info, flush=True)
    cache = Binned(source, sampled.union(val.ids))
    del source
    info["preparation_seconds"] = time.perf_counter() - started
    print("Prepared", len(cache.features), round(info["preparation_seconds"], 2), "s", flush=True)
    reference = None
    for name in args.pools:
        model = copy.deepcopy(base)
        model.pool = name
        optimizer = train.optimizer_for(model, "warm")
        losses = []
        start = time.perf_counter()
        for step, item in enumerate(plan):
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * train.multiplier(step, len(plan))
            loss, _ = train.train_step(model, optimizer, cache, item, DEVICE, MAX_BINS)
            losses.append(loss)
            if (step + 1) % 100 == 0:
                print(name, step + 1, len(plan), round(time.perf_counter() - start, 2), flush=True)
        elapsed = time.perf_counter() - start
        stats, loss = evaluate(model, cache, val, args.pools, out / f"{name}.csv")
        if reference is None:
            reference = loss
        contrast = paired_contrast(val, (loss-reference)[None, :], short_pairs)
        item = dict(train_seconds=elapsed, train_last_quarter=float(np.mean(losses[3*len(plan)//4:])),
                    validation=stats[name], validation_readouts=stats, delta_vs_first=contrast)
        info["results"][name] = item
        train.save_file(out / f"{name}.pt", lambda path: torch.save(model.state_dict(), path))
        train.dump(out / "summary.json", info)
        print(name, item, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=(0, 1, 2), type=int, default=0)
    parser.add_argument("--budget", type=int, default=10000)
    parser.add_argument("--pools", choices=POOLS, nargs="+", default=list(POOLS))
    args = parser.parse_args()
    if args.budget < 1 or len(args.pools) != len(set(args.pools)):
        parser.error("Expected positive budget and distinct pooling rules")
    run(args)
