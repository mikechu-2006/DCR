"""Validation-only readout changes on fixed CNN checkpoints, no refitting of network weights."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_history_paths import add_paths, parse_paths, validation  # noqa: E402
from dcr.cnn_history import CNNHistory  # noqa: E402
from dcr.cnn_history_data import ChartCache  # noqa: E402
from dcr.cnn_history_eval import _read_scores, paired_contrast  # noqa: E402
from dcr.cnn_history_train import digest, dump, groups  # noqa: E402


def readouts(r, p):
    """Sort the scored onsets once. Partial mass at the top-k boundary is allowed."""
    mask = p > 0
    x, w = r[mask].astype(np.float64), p[mask].astype(np.float64)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Missing onsets or nonfinite score")
    order = np.argsort(-x)
    x, w = x[order], w[order]
    w = w / w.sum()
    mass = w.cumsum()
    first = (w * x).cumsum()
    mu = first / mass
    second = (w * x**2).cumsum()
    # Evaluate each positive-part objective at all breakpoints r_i. The last
    # index below the target identifies the active set at the unique root.
    linear = first - x * mass
    square = second - 2 * x * first + mass * x**2
    out = dict(mean=first[-1], maximum=x[0])
    for frac in (0.01, 0.05, 0.10):
        out[f"top{frac:g}"] = x @ np.minimum(w, np.maximum(frac - (mass - w), 0)) / frac
    for temp in (0.1, 0.3, 1.0):
        out[f"lme{temp:g}"] = x[0] + temp * np.log(w @ np.exp((x - x[0]) / temp))
    for level in (0.01, 0.1):
        k = np.flatnonzero(linear <= level)[-1]
        out[f"p1_{level:g}"] = mu[k] - level / mass[k]
    for scale in (0.025, 0.05, 0.10, 0.20, 0.40, 0.80):
        target = scale**2
        k = np.flatnonzero(square <= target)[-1]
        var = max(0., second[k] / mass[k] - mu[k]**2)
        root = mu[k] - np.sqrt(max(0., target / mass[k] - var))
        out[f"p2_{scale:g}"] = root
    return out


@torch.no_grad()
def run(args):
    path = args.run_dir / str(args.seed) / args.stage / args.arm
    state = torch.load(path / "final.pt", weights_only=True, map_location="cpu")
    cfg = state["config"]
    cache = ChartCache(args.cache_dir)
    if (cfg["cache_sha256"] != digest(args.cache_dir / "index.json")
            or (cfg["seed"], cfg["arm"], cfg["stage"]) != (args.seed, args.arm, args.stage)):
        raise ValueError("Wrong checkpoint or cache")
    val = validation(args.legacy)
    saved, lengths = _read_scores(path / "val_scores.csv", val)
    model = CNNHistory(args.arm, args.seed, cfg["query_chunk"])
    model.load_state_dict(state["model"])
    model.eval().to(args.device)
    rows = {}
    for i, ids in enumerate(groups(val.ids, cache.frames, cfg["max_frames"])):
        x, h, p, n = cache.batch(ids)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
            score, details = model(x.to(args.device), h.to(args.device), p.to(args.device),
                                   n.to(args.device), return_details=True)
        rr = details["r"].cpu().numpy()
        for bid, r, weights, d in zip(ids, rr, p.numpy(), score.tolist()):
            out = readouts(r, weights)
            if abs(d - out["p2_0.1"]) > 1e-5:
                raise ArithmeticError(f"Independent threshold mismatch for {bid}")
            rows[bid] = dict(original=d, **out)
        if i % 20 == 0:
            print(args.arm, len(rows), flush=True)
    table = pd.DataFrame.from_dict(rows, orient="index").loc[val.ids]
    original = val.vector(saved)
    diff = np.abs(table.original.to_numpy() - original)
    error = dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                 correlation=float(np.corrcoef(original, table.original)[0, 1]))
    if args.device == "cuda" and diff.max() > 0.001:
        raise ValueError(f"Check GPU replication {error}")
    metrics = {k: val.evaluate(table[k].to_dict()) for k in table}
    short = lengths <= 12000
    ref = val.losses(table.original.to_numpy(), metrics["original"]["beta"])
    for key, value in metrics.items():
        loss = val.losses(table[key].to_numpy(), value["beta"])
        value["delta_nll"] = float(np.average(loss - ref, weights=val.weight))
        if key != "original":
            value["ci"] = paired_contrast(val, (loss-ref)[None, :],
                                          short[val.ia] & short[val.ib])["ci_95"]
    dest = args.run_dir / "explore" / f"pool_{args.device}" / str(args.seed) / args.stage
    dest.mkdir(exist_ok=True, parents=True)
    table.to_csv(dest / f"{args.arm}.csv", index_label="beatmap_id")
    dump(dest / f"{args.arm}.json", dict(arm=args.arm, seed=args.seed, precision=args.device,
         coverage=val.coverage, reference_nll=state["val"]["nll"], replication=error,
         checkpoint_sha256=digest(path / "final.pt"), metrics=metrics))
    print(args.arm, error, {k: round(v["nll"], 6) for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", default="joint", choices=("joint", "warm"))
    parser.add_argument("--arm", choices=list("ABCDE"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(parse_paths(parser))
