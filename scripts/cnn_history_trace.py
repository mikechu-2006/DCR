"""Trace memory use on the validation charts only, with all interventions in FP32."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_history_paths import add_paths, parse_paths  # noqa: E402
from dcr.cnn_history import CNNHistory, square_threshold  # noqa: E402
from dcr.cnn_history_data import ChartCache  # noqa: E402
from dcr.cnn_history_train import digest, dump, groups  # noqa: E402
from scripts.cnn_history_memory_probe import correction, recent, validation  # noqa: E402
from scripts.cnn_history_pool_train import aggregate  # noqa: E402


@torch.no_grad()
def run(args):
    arm, views = args.arm, args.views
    val = validation(args.legacy)
    cache = ChartCache(args.cache_dir)
    folder = args.run_dir / str(args.seed) / "joint" / arm
    path = folder / f"views_{views}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if cfg["cache_sha256"] != digest(args.cache_dir / "index.json"):
        raise ValueError("Cache mismatch")
    if (cfg["seed"], cfg["stage"], cfg["arm"]) != (args.seed, "joint", arm):
        raise ValueError("Wrong checkpoint")
    model = CNNHistory(arm, args.seed, cfg["query_chunk"]).eval()
    model.load_state_dict(state["model"])
    gen = torch.Generator().manual_seed(20261213)
    scores, stats = {}, {}
    for j, ids in enumerate(groups(val.ids, cache.frames, cfg["max_frames"])):
        x, hist, p, lengths = cache.batch(ids)
        original, out = model(x, hist, p, lengths, return_details=True)
        d, m, s = out["d"], out["m"], out["s"]
        gate = model.history.gate(out["h"])
        n = (lengths + 19) // 20
        index = torch.arange(m.size(1))[None]
        valid = index < n[:, None]
        reverse = (n[:, None] - 1 - index).clamp_min(0)
        shuffled = torch.rand(m.shape[:2], generator=gen).masked_fill(~valid, 2).argsort(1)
        def reorder(order):
            return m.gather(1, order[..., None].expand_as(m)) * valid[..., None]

        center = m.sum(1, keepdim=True) / n[:, None, None]
        # Freeze the multiset of past memory vectors within each chart. These
        # retrospective controls use future info and cannot be deployed causally.
        alt = dict(zero=d, mean_memory=d + correction(gate, center.expand_as(m)),
                   reverse=d + correction(gate, reorder(reverse)),
                   permute=d + correction(gate, reorder(shuffled)),
                   scalar_shift=d + (p * s).sum(1, keepdim=True) / p.sum(1, keepdim=True))
        if arm == "C":
            for k in (1, 3, 5, 8, 13):
                short = recent(model.history, hist, lengths, m, k, 2048)
                alt[f"recent{k}"] = d + correction(gate, short)
        other, _ = square_threshold(torch.cat(list(alt.values())), p.repeat(len(alt), 1))
        batch_scores = dict(zip(alt, other.chunk(len(alt))))
        batch_scores["original"] = original
        for name, r in (("full", d + s), ("no_memory", d)):
            batch_scores["linear_" + name] = aggregate(r, p, "p1_0.01")
            batch_scores["wide_" + name] = aggregate(r, p, "p2_0.3")
        for name, values in batch_scores.items():
            scores.setdefault(name, {}).update(zip(ids, values.tolist()))
        values = dict(abs_s=(p * s.abs()).sum(1) / p.sum(1),
                      abs_s_active=(out["w"] * s.abs()).sum(1),
                      gate_rms=((p * gate.square().mean(-1)).sum(1) / p.sum(1)).sqrt(),
                      memory_rms=(m.square().mean(-1).sum(1) / n).sqrt())
        for name, y in values.items():
            stats.setdefault(name, []).extend(y.tolist())
        if j % 25 == 0:
            print(arm, views, len(scores["original"]), flush=True)
    beta = state["val"]["beta"]
    metrics = {}
    for name, pred in scores.items():
        row = val.evaluate(pred)
        row["nll_fixed"] = val.evaluate(pred, beta)["nll"]
        metrics[name] = row
    dest = args.run_dir / "explore" / "trace"
    dest.mkdir(parents=True, exist_ok=True)
    result = dict(seed=args.seed, stage="joint", arm=arm, filename=path.name,
                  step=state["step"], checkpoint_sha256=digest(path), precision="cpu-fp32",
                  archive_val=state["val"], metrics=metrics, coverage=val.coverage,
                  means={k: float(np.mean(y)) for k, y in stats.items()})
    dump(dest / f"{args.seed}_{arm}_{views}.json", result)
    print(result["means"], {k: row["nll"] for k, row in metrics.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_paths(ap)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", choices=list("BCDE"), required=True)
    ap.add_argument("--views", type=int, default=300000, choices=[150000, 200000, 250000, 300000])
    run(parse_paths(ap))
