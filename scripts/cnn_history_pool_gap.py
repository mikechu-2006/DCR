"""Does the seed-0 aggregation change help on previously trained charts too?"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_history_paths import add_paths, parse_paths  # noqa: E402
from dcr.cnn_history import CNNHistory  # noqa: E402
from dcr.cnn_history_data import ChartCache  # noqa: E402
from dcr.cnn_history_train import digest, dump, groups  # noqa: E402
from scripts.cnn_history_pool import readouts  # noqa: E402
from dcr.cnn_history_eval import development_rows  # noqa: E402
from scripts.master_table_fixed180 import fit_beta  # noqa: E402

KEYS = ("p2_0.1", "p2_0.2", "p2_0.4", "p1_0.01", "top0.01", "mean", "maximum")


def pair_table(records, ids):
    """Retain original player-segment sizes, including charts outside the sample."""
    pos = dict(zip(ids, range(len(ids))))
    sizes = records.groupby("player_id").size()
    rows = records[records.beatmap_id.isin(ids)]
    batches = []
    for player, g in rows.groupby("player_id"):
        if len(g) < 2:
            continue
        ia, ib = np.triu_indices(len(g), 1)
        idx = np.array([pos[i] for i in g.beatmap_id])
        loss = g.loss.to_numpy()
        y = (np.sign(loss[ib] - loss[ia]) + 1) / 2
        batches.append((idx[ia], idx[ib], y, np.full(len(y), 2 / (sizes.at[player] - 1))))
    return [np.concatenate(col) for col in zip(*batches)]


def sensitivity(r, p, row):
    out = {}
    for key in KEYS[:4]:
        a = p * ((r > row[key]) if key.startswith("p1") else (r - row[key]).clip(min=0))
        w = a / a.sum()
        out[key] = [float(p[w > 0].sum() / p.sum()), float(w.max()), float(1. / (w @ w))]
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["train", "val"], required=True)
    add_paths(ap)
    args = parse_paths(ap)
    records = development_rows(args.legacy, with_train=True)
    records = records[records.split == args.split]
    ids = sorted(map(int, records.beatmap_id.unique()))
    if args.split == "train":
        ids = sorted(np.random.default_rng(20261213).choice(ids, len(ids) // 4, replace=False).tolist())
    ia, ib, y, w = pair_table(records, ids)
    print(args.split, len(ids), "charts", len(ia), "pairs", flush=True)
    cache = ChartCache(args.cache_dir)
    path = args.run_dir / "0/joint/E/final.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    cfg = state["config"]
    if cfg["cache_sha256"] != digest(args.cache_dir / "index.json"):
        raise ValueError("Cache mismatch")
    model = CNNHistory("E", 0, cfg["query_chunk"]).eval()
    model.load_state_dict(state["model"])
    rows, diagnostic = {}, []
    for j, group in enumerate(groups(ids, cache.frames, cfg["max_frames"])):
        x, hist, counts, lengths = cache.batch(group)
        original, info = model(x, hist, counts, lengths, return_details=True)
        for bid, rr, pp, root in zip(group, info["r"].numpy(), counts.numpy(), original.tolist()):
            r, p = rr[pp > 0].astype(float), pp[pp > 0].astype(float)
            row = readouts(r, p)
            if abs(root - row["p2_0.1"]) > 1e-5:
                raise ValueError("Independent aggregation failed")
            rows[bid] = row
            diagnostic.append(sensitivity(r, p, row))
        if j % 25 == 0:
            print(len(rows), flush=True)
    table = pd.DataFrame.from_dict(rows, orient="index").loc[ids]
    results = dict(samples=len(ids), split=args.split, pairs=len(ia),
                   checkpoint=digest(path), metrics={}, medians={})
    for key in KEYS:
        d = table[key].to_numpy()
        beta = fit_beta(d, ia, ib, y, w)
        z = d[ib] - d[ia]
        def objective(t):
            return float(np.average(np.logaddexp(0., t * z) - y * t * z, weights=w))
        results["metrics"][key] = dict(nll=objective(beta), beta=beta, fixed1=objective(1.))
    for key in KEYS[:4]:
        medians = np.median([v[key] for v in diagnostic], axis=0)
        results["medians"][key] = dict(zip(("active_mass", "max_grad", "effective_tokens"), medians.tolist()))
    dest = args.run_dir / "explore" / f"pool_gap_{args.split}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dump(dest, results)
    print(results)


if __name__ == "__main__":
    main()
