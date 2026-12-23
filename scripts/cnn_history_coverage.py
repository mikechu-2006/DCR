"""Validation-only threshold grids and local receptive-field unions for E."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cnn_history_paths import add_paths, parse_paths  # noqa: E402
from dcr.cnn_history import CNNHistory  # noqa: E402
from dcr.cnn_history_data import ChartCache  # noqa: E402
from dcr.cnn_history_train import digest, groups  # noqa: E402
from scripts.cnn_history_memory_probe import validation  # noqa: E402

FACTORS = (.25, .375, .5, .75, 1., 1.5, 2., 3., 4.)
GRID = {f"p{power}_{base * factor:g}": (power, base * factor)
        for power, base in ((1, .01), (2, .2)) for factor in FACTORS}
DETAILS = ("p2_0.1", "p2_0.2", "p2_0.3", "p2_0.4", "p1_0.01")


def roots(r, p, grid=GRID):
    """All thresholds on the same set of scored positions."""
    idx = np.argsort(-r)
    x, w = r[idx], p[idx] / p.sum()
    mass = np.cumsum(w)
    first, second = np.cumsum(w*x), np.cumsum(w*x*x)
    linear = first - x*mass
    square = second - 2*x*first + mass*x*x
    out = {}
    for name, (k, a) in grid.items():
        key = linear if k == 1 else square
        i = np.flatnonzero(key <= a**k)[-1]
        mu = first[i] / mass[i]
        if k == 1:
            d = mu - a / mass[i]
        else:
            d = mu - np.sqrt(max(0., a*a/mass[i] - max(0., second[i]/mass[i] - mu*mu)))
        if not np.isclose(w @ np.maximum(0., x-d)**k, a**k, rtol=1e-6, atol=1e-10):
            raise ValueError(f"Invalid root {name}")
        out[name] = float(d)
    return out


def gradient(x, p, name, score):
    a = p * ((x > score) if GRID[name][0] == 1 else np.maximum(0., x-score))
    return a / a.sum()


def intervals(centers, n):
    """Union of [2i-258, 2i+259) on the valid 100 Hz grid."""
    centers = np.sort(centers)
    starts, ends = np.maximum(centers - 258, 0), np.minimum(centers + 259, n)
    new = starts[1:] > ends[:-1]
    return starts[np.r_[True, new]], ends[np.r_[new, True]]


def describe(t, p, g, n):
    centers = 2 * t
    left, right = intervals(centers[g > 0], n)
    frames = (right - left).sum()
    covered = np.searchsorted(left, centers, side="right") > np.searchsorted(right, centers, side="right")
    top = np.argsort(-g, kind="stable")
    count = np.searchsorted(g[top].cumsum(), .9) + 1
    l90, r90 = intervals(centers[top[:count]], n)
    return dict(n_active=int((g > 0).sum()), effective=float(1/(g @ g)), max_grad=float(g.max()),
                segments=len(left), seconds=float(frames/100), time_share=float(frames/n),
                notes=int(p[covered].sum()), note_share=float(p[covered].sum()/p.sum()),
                top90=int(count), top90_seconds=float((r90-l90).sum()/100))


def chart(r, p, n):
    t = np.flatnonzero(p)
    x, w = r[t].astype(float), p[t].astype(float)
    scores = roots(x, w)
    out = dict(n_frames=int(n), n_notes=int(w.sum()), nonempty=len(t), **scores)
    for name in DETAILS:
        g = gradient(x, w, name, scores[name])
        for field, value in describe(t, w, g, n).items():
            out[f"{name}/{field}"] = value
    return out


@torch.no_grad()
def run(args):
    state = torch.load(args.run_dir / str(args.seed) / "joint/E/final.pt",
                       map_location="cpu", weights_only=True)
    cfg = state["config"]
    if (cfg["seed"], cfg["stage"], cfg["arm"]) != (args.seed, "joint", "E"):
        raise ValueError("Wrong validation checkpoint")
    if digest(args.cache_dir / "index.json") != cfg["cache_sha256"]:
        raise ValueError("Cache mismatch")
    model = CNNHistory("E", args.seed, cfg["query_chunk"]).eval()
    model.load_state_dict(state["model"])
    val = validation(args.legacy)
    cache = ChartCache(args.cache_dir)
    dest = args.run_dir / "explore"
    archive = pd.read_csv(dest / f"pool_cpu/{args.seed}/joint/E.csv", index_col=0).loc[val.ids]
    rows = {}
    for j, ids in enumerate(groups(val.ids, cache.frames, cfg["max_frames"])):
        x, hist, mass, lengths = cache.batch(ids)
        _, info = model(x, hist, mass, lengths, return_details=True)
        for bid, r, p, n in zip(ids, info["r"].numpy(), mass.numpy(), lengths.tolist()):
            rows[bid] = chart(r, p, n)
        if j % 25 == 0:
            print(args.seed, len(rows), flush=True)
    table = pd.DataFrame.from_dict(rows, orient="index").loc[val.ids]
    for name in set(GRID) & set(archive.columns):
        np.testing.assert_allclose(table[name], archive[name], rtol=0, atol=1e-4)
    table.to_csv(dest / f"coverage_{args.seed}.csv", index_label="beatmap_id")
    print(args.seed, len(rows), "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--seed", type=int, default=0, choices=[0, 1, 2])
    run(parse_paths(parser))
