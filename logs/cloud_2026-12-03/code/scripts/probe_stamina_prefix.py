#!/usr/bin/env python
"""Fit S (d + s) or DS (single ds) linear heads on frozen prefix states z_i.

S :  d_i = h_i @ w_d (fixed E2 head), s_i = z_i @ w_s,  x_C = A(d+s)
DS:  ds_i = z_i @ w_ds,                                   x_C = A(ds)

z_i is the causal upper-Transformer state U([0,i]) from
scripts/extract_prefix_states.py.  Both modes use the same frozen z_i, the same
fixed180 pairs, and the same active-set / exact-NLL fitting as
probe_history_core.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import probe_threshold_pool as ptp  # noqa: E402
import probe_history_core as phc  # noqa: E402

DIM = 512


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--core-cache", default="data/processed/h4c_a20d_core_states")
    ap.add_argument("--prefix-cache", default="data/processed/h4c_a20d_prefix_states")
    ap.add_argument("--split-table", default="data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--mode", choices=["s", "ds"], required=True)
    ap.add_argument("--w-d", default="", help="E2 head for mode=s")
    ap.add_argument("--delta", type=float, default=0.035)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--fit-pairs", type=int, default=2_000_000)
    ap.add_argument("--max-outer", type=int, default=6)
    ap.add_argument("--polish-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def load_prefix(root: Path, split: str, core_index: pd.DataFrame):
    p = root / split / "h.bin"
    z = np.memmap(p, dtype=np.float16, mode="r").reshape(-1, DIM)
    idx = pd.read_parquet(root / split / "index.parquet")
    if len(idx) > len(core_index):
        raise SystemExit(f"{split}: prefix rows {len(idx)} > core rows {len(core_index)}")
    core_sub = core_index.iloc[: len(idx)].reset_index(drop=True)
    for col in ("beatmap_id", "core_idx"):
        if not np.array_equal(idx[col].to_numpy(), core_sub[col].to_numpy()):
            raise SystemExit(f"{split}: prefix/core index mismatch on {col}")
    return z


def core_dot(h, w, chunk=2_000_000):
    n = h.shape[0]
    out = np.empty(n, np.float64)
    w = np.asarray(w, np.float64)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        out[a:b] = h[a:b].astype(np.float32) @ w.astype(np.float32)
    return out


def scores_for(w, s, cores, delta):
    out = {}
    for agg in ("mean", "threshold"):
        out[agg] = phc.score_arm(w, s, cores, delta, agg)
    return out


def fit_one(mode, cache, prefix_root, w_d, args, out_dir):
    tr = cache["train"]
    ztr = load_prefix(prefix_root, "train", pd.read_parquet(Path(args.core_cache) / "train" / "index.parquet"))
    if len(ztr) != len(tr["p"]):
        raise SystemExit("prefix/core length mismatch")
    cores_tr = dict(h=ztr, p=tr["p"], t=tr["t"], ptr=tr["ptr"],
                    chart_ids=tr["chart_ids"])
    if mode == "s":
        if not args.w_d:
            raise SystemExit("--w-d required for mode=s")
        d_tr = core_dot(tr["h"], np.load(args.w_d))
        s_tr = d_tr
    else:
        s_tr = np.zeros(len(tr["p"]), np.float64)
    # noteweight init on the prefix representation
    Xnw = phc.chart_mean(ztr, tr["p"], tr["ptr"])
    w0, obj0 = ptp.fit_logistic(Xnw, np.zeros(len(Xnw)), cache["ia"], cache["ib"],
                                cache["y"], args.lam)
    print(f"[{mode}] init obj={obj0:.6f} |w|={np.linalg.norm(w0):.4f}", flush=True)
    t0 = time.time()
    w, hist = phc.fit_arm(w0, cores_tr, s_tr, cache["ia"], cache["ib"], cache["y"],
                          args.lam, args.delta, args.max_outer, args.polish_steps)
    print(f"[{mode}] fit done {time.time()-t0:.1f}s |w|={np.linalg.norm(w):.4f}", flush=True)
    np.save(out_dir / f"w_{mode}.npy", w.astype(np.float32))
    out = {"mode": mode, "args": vars(args), "init_obj": float(obj0),
           "w_norm": float(np.linalg.norm(w)), "hist": hist, "scores": {}}
    for split in ("val", "test"):
        core_idx = pd.read_parquet(Path(args.core_cache) / split / "index.parquet")
        z = load_prefix(prefix_root, split, core_idx)
        c = cache[split]
        cores = dict(h=z, p=c["p"], t=c["t"], ptr=c["ptr"], chart_ids=c["chart_ids"])
        if mode == "s":
            s = core_dot(c["h"], np.load(args.w_d))
        else:
            s = np.zeros(len(c["p"]), np.float64)
        sc = scores_for(w, s, cores, args.delta)
        rows = {"beatmap_id": np.asarray(c["chart_ids"], np.int64),
                "x": sc["threshold"]}
        for agg, x in sc.items():
            rows[agg] = x
            beta, val_nll = ptp.fit_beta(x, cache[split]["ia"], cache[split]["ib"],
                                         cache[split]["y"]) if split == "val" else (out["scores"]["val"][agg]["beta"], None)
            nll = ptp.pair_nll(x, cache[split]["ia"], cache[split]["ib"],
                               cache[split]["y"], beta)
            out["scores"].setdefault(split, {})[agg] = {
                "beta": float(beta), "pair_nll": float(nll),
                "n_pairs": int(len(cache[split]["y"])),
            }
        pd.DataFrame(rows).to_parquet(out_dir / f"x_{mode}_{split}.parquet", index=False)
        out["diag_" + split] = phc.diagnostics(w, s, cores, args.delta, 3.0)
    (out_dir / f"metrics_{mode}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[{mode}] wrote {out_dir}", flush=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cache = {}
    for s in [x.strip() for x in args.splits.split(",") if x.strip()]:
        lim = args.limit_charts
        cache[s] = phc.load_cores(Path(args.core_cache), s, lim)
        print(f"[{args.mode}] cache {s} charts={len(cache[s]['chart_ids'])} "
              f"cores={len(cache[s]['p'])}", flush=True)
    df = pd.read_parquet(args.split_table)
    tr = df[df.split == "train"].copy()
    tr = tr[tr.beatmap_id.isin(set(int(c) for c in cache["train"]["chart_ids"]))]
    pos_tr = {int(c): i for i, c in enumerate(cache["train"]["chart_ids"])}
    items = tr.beatmap_id.map(pos_tr).to_numpy(np.int64)
    loss_tr = tr.loss.to_numpy(np.float64)
    groups = [np.asarray(g) for g in tr.groupby("player_id", sort=False).indices.values()]
    ia, ib, y, total = ptp.sample_pairs(items, loss_tr, groups, args.fit_pairs, rng)
    cache["ia"], cache["ib"], cache["y"] = ia, ib, y
    print(f"[{args.mode}] fit pairs {len(y)} / {total}", flush=True)
    for split in ("val", "test"):
        pos = {int(c): i for i, c in enumerate(cache[split]["chart_ids"])}
        tab = df[df.split == split]
        tab = tab[tab.beatmap_id.isin(set(pos))]
        cache[split]["ia"], cache[split]["ib"], cache[split]["y"] = ptp.build_pairs(tab, pos)
        print(f"[{args.mode}] {split} pairs {len(cache[split]['y'])}", flush=True)
    fit_one(args.mode, cache, Path(args.prefix_cache), args.w_d, args, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
