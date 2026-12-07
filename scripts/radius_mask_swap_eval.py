#!/usr/bin/env python3
"""Old-checkpoint mask-swap diagnostic scores.

The round-1 B was trained on the +-128 embeddings of step 9307.  We apply the
same w_A, the same train z-score statistics and the same B heads to embeddings
produced by the same weights with a +-512 upper mask, then write per-chart
scores.  Use scripts/paired_bootstrap_scores.py to get beta-frozen val/test
record deltas.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_core_readout import fit_beta, metrics, pair_arrays  # noqa: E402


def log(m):
    print(f"[mask-swap] {m}", flush=True)


def whiten(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def make_head(hidden: int) -> nn.Module:
    # Same module layout as fit_readout_arms.train_residual_mlp2 saves.
    return nn.Sequential(nn.Linear(512, hidden), nn.GELU(), nn.Linear(hidden, 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--legacy-dir", type=Path, required=True)
    ap.add_argument("--emb-l128", type=Path, required=True)
    ap.add_argument("--emb-l512", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.split_table)
    st = np.load(args.legacy_dir / "feature_stats.npz")
    mu, sd = st["mu"].astype(np.float64), st["sd"].astype(np.float64)
    w_a = np.load(args.legacy_dir / "A" / "w.npy").astype(np.float64)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    heads = []
    for seed in seeds:
        h = torch.load(args.legacy_dir / "B" / f"s{str(seed).zfill(2)}" / "head.pt",
                       map_location="cpu", weights_only=False)
        net = make_head(int(h.get("hidden", 128)))
        net.load_state_dict(h["state_dict"], strict=True)
        net.eval()
        heads.append(net)

    res = {"legacy_dir": str(args.legacy_dir), "seeds": seeds}
    for tag, d in (("l128", args.emb_l128), ("l512", args.emb_l512)):
        out_tag = args.out / tag
        out_tag.mkdir(parents=True, exist_ok=True)
        ens = {}
        per_seed = []
        for split in ("train", "val", "test"):
            z = np.load(d / f"emb_{split}.npz")
            ids = z["ids"].astype(np.int64)
            Z = (whiten(z["z"].astype(np.float64)) - mu) / sd
            base = Z @ w_a
            xs = []
            with torch.no_grad():
                Zt = torch.as_tensor(Z, dtype=torch.float32)
                for net in heads:
                    xs.append(base + net(Zt).squeeze(-1).numpy().astype(np.float64))
            if split == "train":
                ens["train"] = np.mean(xs, axis=0)
            else:
                ens[split] = np.mean(xs, axis=0)
                for k, x in enumerate(xs):
                    pd.DataFrame({"beatmap_id": ids, "x": x}).to_parquet(
                        out_tag / f"s{k:02d}_scores_{split}.parquet", index=False)
                pd.DataFrame({"beatmap_id": ids, "x": ens[split]}).to_parquet(
                    out_tag / f"ensemble_scores_{split}.parquet", index=False)
            per_seed.append(xs)
        # beta and record metrics on the ensemble (val beta frozen to test)
        cmap = {int(b): i for i, b in enumerate(ids)}
        split_pairs = {}
        for split in ("val", "test"):
            z = np.load(d / f"emb_{split}.npz")
            ids_s = z["ids"].astype(np.int64)
            cmap_s = {int(b): i for i, b in enumerate(ids_s)}
            sub = df[df.split == split]
            sub = sub[sub.beatmap_id.astype(int).isin(cmap_s)].reset_index(drop=True)
            split_pairs[split] = (cmap_s, pair_arrays(sub, cmap_s, 0, 0))
        # rebuild ensembles keyed by split ids
        val_ids = np.load(d / "emb_val.npz")["ids"].astype(np.int64)
        test_ids = np.load(d / "emb_test.npz")["ids"].astype(np.int64)
        vex = pd.read_parquet(out_tag / "ensemble_scores_val.parquet").set_index("beatmap_id")["x"]
        tex = pd.read_parquet(out_tag / "ensemble_scores_test.parquet").set_index("beatmap_id")["x"]
        xv = vex.reindex(val_ids).to_numpy(np.float64)
        xt = tex.reindex(test_ids).to_numpy(np.float64)
        ia, ib, y, w, pp = split_pairs["val"][1]
        beta, _ = fit_beta(xv, ia, ib, y, w)
        mv = metrics(xv, ia, ib, y, w, pp, beta)
        ia, ib, y, w, pp = split_pairs["test"][1]
        mt = metrics(xt, ia, ib, y, w, pp, beta)
        res[tag] = {"beta": beta, "val": mv, "test": mt}
        log(f"{tag}: beta={beta:.4f} val={mv['record']:.6f} test={mt['record']:.6f}")
    (args.out / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    (args.out / "beta.json").write_text(json.dumps(
        {"l128": res["l128"]["beta"], "l512": res["l512"]["beta"]}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
