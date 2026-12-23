"""Measure memory sensitivity to the 300 completed history buckets before t=60s."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cnn_history_paths import add_paths, parse_paths, validation  # noqa: E402
from dcr.cnn_history import CNNHistory  # noqa: E402
from dcr.cnn_history_data import _rasterize  # noqa: E402
from dcr.cnn_history_train import digest, dump  # noqa: E402


def jacobian_norms(history, raw, lengths):
    """Frobenius norm of dm_last/du_t. The last (uncompleted) bucket is excluded."""
    captured = []

    def retain(module, args, output):
        u = output.detach().requires_grad_(True)
        captured.append(u)
        return u

    handle = history.encoder.register_forward_hook(retain)
    try:
        target = history.memory(raw, lengths)[:, -1]
    finally:
        handle.remove()
    # Charts in the minibatch are independent, so one VJP per output channel
    # suffices for per-chart blocks of the Jacobian.
    u, = captured
    norms = torch.zeros(u.shape[:2], dtype=torch.float64)
    for k in range(4):
        grad, = torch.autograd.grad(target[:, k].sum(), u, retain_graph=k < 3)
        norms += grad.double().square().sum(-1)
    if norms[:, -1].any() or not torch.isfinite(norms).all() or (norms.sum(1) <= 0).any():
        raise ValueError("Unexpected noncausal, zero or nonfinite Jacobian")
    return norms[:, :-1].sqrt().flip(1)


def profile(weights):
    p = weights / weights.sum(1, keepdims=True)
    seconds = ((p.cumsum(1) < .9).sum(1) + 1) / 5
    return dict(median_seconds_90=float(np.median(seconds)),
                seconds_90_p10_p90=np.quantile(seconds, [.1, .9]).tolist(),
                mean_older={str(k/5): float(p[:, k:].sum(1).mean())
                            for k in (1, 5, 13, 50, 150)},
                mean_lag_profile=p.mean(0).tolist())


def prefixes(root, count, legacy):
    table = pd.read_csv(root / "0/joint/A/val_scores.csv").set_index("beatmap_id")
    sums = pd.read_csv(ROOT / "manifests/report_charts.csv.gz").set_index("beatmap_id").checksum
    if sorted(table.index) != validation(legacy).ids or not table.index.is_unique:
        raise ValueError("Expected the complete validation chart list")
    eligible = sorted(table[table.n_frames > 6000].index)
    ids = sorted(np.random.default_rng(20261213).choice(eligible, count, replace=False).tolist())
    inputs = []
    for i in ids:
        path = ROOT / f"data/osu_cache/{i}.osu"
        if hashlib.md5(path.read_bytes()).hexdigest() != sums.at[i]:
            raise ValueError(f"Chart mismatch: {i}")
        _, raw, _ = _rasterize(path)
        if raw.shape[1] != table.at[i, "n_frames"]:
            raise ValueError(f"Frame mismatch: {i}")
        # At 60s the bucket starting at 60s cannot yet contribute.
        inputs.append(torch.as_tensor(np.pad(raw[:, :6000], ((0, 0), (0, 20))), dtype=torch.float32))
    return torch.stack(inputs), ids, len(eligible)


def run(args):
    x, ids, eligible = prefixes(args.run_dir, args.count, args.legacy)
    result = dict(eligible=eligible, charts=ids, seconds=60, branches={})
    for seed in args.seeds:
        tags = ["initial/C", "joint/C"]
        if seed == 0:
            tags += ["frozen/C", "joint/B", "joint/D", "joint/E"]
        for tag in tags:
            stage, arm = tag.split("/")
            model = CNNHistory(arm, seed, 512).eval().requires_grad_(False)
            sha = None
            if stage != "initial":
                file = args.run_dir / str(seed) / tag / "final.pt"
                state = torch.load(file, map_location="cpu", weights_only=True)
                cfg = state["config"]
                if (cfg["stage"], cfg["arm"], cfg["seed"]) != (stage, arm, seed):
                    raise ValueError(f"Wrong checkpoint {file}")
                model.load_state_dict(state["model"])
                sha = digest(file)
            norms = [jacobian_norms(model.history, batch, torch.full((len(batch),), 6001))
                     for batch in x.split(24)]
            summary = profile(torch.cat(norms).numpy())
            result["branches"][f"{seed}/{tag}"] = dict(summary, sha256=sha)
            print(seed, tag, summary["median_seconds_90"], summary["mean_older"], flush=True)
    dest = args.run_dir / "explore/lags.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dump(dest, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], choices=[0, 1, 2])
    parser.add_argument("--count", type=int, default=384)
    run(parse_paths(parser))
