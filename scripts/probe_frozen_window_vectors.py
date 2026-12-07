#!/usr/bin/env python3
"""probe_frozen_window_vectors -- how far do the frozen a20d window vectors go?

Diagnostic for the B0 pilot.  Stage 0 cached one 512-d vector per 16 s window
from the *frozen* a20d encoder.  B0 (level-2 cross-window Transformer) scored
pair NLL 0.59566 on test.  Two very different explanations fit that number:

  a) the frozen features themselves do not rank difficulty well, so no head can
     do much better; or
  b) the B0 training recipe is at fault and a simpler head on the same vectors
     would do better.

This script settles it: it pools each chart's window vectors (the same
valid-window mean the C/D arms use), fits a plain linear Bradley-Terry head on
train pairs only, and writes d_val / d_test in the standard arm layout so the
official engine (scripts/rank_metric_suite.py, beta fitted on val and frozen)
reports it next to C/D/B0.

Because the head is linear, the only thing that can make it good is the frozen
feature geometry.  If it lands near 0.57-0.58, B0's 0.5957 is a training
problem.  If it lands near 0.595, the frozen features are the limit.

    python scripts/probe_frozen_window_vectors.py \
        --window-cache data/processed/h4c_a20d_window_vectors \
        --split-table data/processed/step1_h4c_s1.parquet \
        --out-dir results/d2v_e1_e3/h4c/a20d/b0/probe_linear/s1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

import step2_chart_encoder as sce  # noqa: E402
from add_external_arms import fit_bt, sample_pairs  # noqa: E402
from d2v_main.window_cache import WindowVectorStore  # noqa: E402


def chart_vectors(store: WindowVectorStore, ids, pool: str) -> np.ndarray:
    out = np.zeros((len(ids), store.dim), np.float32)
    for i, c in enumerate(ids):
        h, valid, _, _ = store.get(int(c))
        w = valid.astype(np.float32)
        v = (h * w[:, None]).sum(0) / max(1.0, float(w.sum()))
        if pool == "meanl2":
            n = float(np.linalg.norm(v))
            v = v / n if n > 0 else v
        out[i] = v
    return out


def pair_nll(scores: np.ndarray, ia, ib, y) -> float:
    u = scores[ib].astype(np.float64) - scores[ia].astype(np.float64)
    return float((np.logaddexp(0.0, u) - y * u).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window-cache", required=True)
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--pool", choices=["mean", "meanl2", "both"], default="both")
    ap.add_argument("--features-npy", default=None,
                    help="optional (n_charts, dim) feature file to probe instead of "
                         "pooling the window vectors (e.g. level-2 [CLS] features)")
    ap.add_argument("--features-ids", default=None,
                    help="chart ids of --features-npy, same order as its rows")
    ap.add_argument("--zscore", action="store_true", default=True)
    ap.add_argument("--no-zscore", dest="zscore", action="store_false")
    ap.add_argument("--fit-pairs", type=int, default=2_000_000)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dim = 512
    cache_dir = Path(args.window_cache)
    present = [s for s in ("train", "val", "test") if (cache_dir / ("%s.parquet" % s)).exists()]
    if "train" not in present or "val" not in present:
        raise SystemExit("window cache needs train and val; found %s" % present)
    paths = [cache_dir / ("%s.parquet" % s) for s in present]
    store = WindowVectorStore.load(paths, dim, max_windows=24)
    print("[probe] charts in cache: %d" % len(store), flush=True)

    df = pd.read_parquet(args.split_table)
    df = df[df.beatmap_id.isin(set(store.row))]
    splits = {s: df[df[args.split_col] == s].copy() for s in present}
    ids = {s: sorted(splits[s].beatmap_id.unique().tolist()) for s in splits}
    print("[probe] charts " + " ".join("%s=%d" % (s, len(ids[s])) for s in present),
          flush=True)

    all_ids = [c for s in present for c in ids[s]]
    pos = {int(c): i for i, c in enumerate(all_ids)}
    n_tr = len(ids["train"])

    Xf = None
    if args.features_npy:
        if not args.features_ids:
            raise SystemExit("--features-npy needs --features-ids")
        fids = np.load(args.features_ids).astype(np.int64).tolist()
        if sorted(int(c) for c in fids) != sorted(all_ids):
            raise SystemExit("feature ids do not match the split/cache chart set")
        fpos = {int(c): i for i, c in enumerate(fids)}
        raw = np.load(args.features_npy).astype(np.float32)
        if raw.shape != (len(fids), dim):
            raise SystemExit("features shape %s != (%d, %d)"
                             % (tuple(raw.shape), len(fids), dim))
        Xf = raw[[fpos[int(c)] for c in all_ids]]
        pools = ["custom"]
    else:
        pools = ["mean", "meanl2"] if args.pool == "both" else [args.pool]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"window_cache": str(args.window_cache),
              "split_table": str(args.split_table),
              "pool": args.pool, "zscore": bool(args.zscore),
              "fit_pairs": int(args.fit_pairs), "lam": float(args.lam),
              "n_charts": {s: len(ids[s]) for s in present},
              "probes": {}}

    for pool in pools:
        X = Xf.copy() if pool == "custom" else chart_vectors(store, all_ids, pool)
        Xtr = X[:n_tr]
        if args.zscore:
            mu = Xtr.mean(0)
            sd = Xtr.std(0)
            sd = np.where(sd > 0, sd, 1.0)
            X = ((X - mu) / sd).astype(np.float32)
        print("[probe] pool=%s X=%s" % (pool, X.shape), flush=True)

        tab = splits["train"]
        items = tab.beatmap_id.map(pos).to_numpy(np.int64)
        loss = tab["loss"].to_numpy(np.float64)
        groups = [np.asarray(g) for g in
                  tab.groupby("player_id", sort=False).indices.values()]
        rng = np.random.default_rng(args.seed)
        ia, ib, y, total = sample_pairs(items, loss, groups, args.fit_pairs, rng)
        w, obj = fit_bt(X, ia, ib, y, args.lam)
        # A second, disjoint train sample: fit quality without the L2 term.
        rng2 = np.random.default_rng(args.seed + 1)
        ia2, ib2, y2, _ = sample_pairs(items, loss, groups, args.fit_pairs, rng2)
        sc = X @ w.astype(np.float32)
        train_holdout = pair_nll(sc, ia2, ib2, y2)
        va = splits["val"]
        vi = va.beatmap_id.map(pos).to_numpy(np.int64)
        vl = va["loss"].to_numpy(np.float64)
        vg = [np.asarray(g) for g in va.groupby("player_id", sort=False).indices.values()]
        rng3 = np.random.default_rng(args.seed + 2)
        ia3, ib3, y3, _ = sample_pairs(vi, vl, vg, args.fit_pairs, rng3)
        val_beta1 = pair_nll(sc, ia3, ib3, y3)
        rec = {"fit_obj": float(obj), "fit_pairs": int(y.size),
               "train_pairs_total": int(total),
               "train_holdout_nll_beta1": train_holdout,
               "val_nll_beta1": val_beta1,
               "w_norm": float(np.linalg.norm(w)),
               "w_abs_mean": float(np.abs(w).mean())}
        print("[probe] pool=%s fit_obj=%.5f train_holdout=%.5f val_beta1=%.5f "
              "|w|=%.3f"
              % (pool, obj, train_holdout, val_beta1, rec["w_norm"]), flush=True)

        for split in [s for s in ("val", "test") if s in ids]:
            sids = ids[split]
            d = {int(c): float(sc[pos[int(c)]]) for c in sids}
            pd.DataFrame({"beatmap_id": list(d.keys()),
                          "d": list(d.values())}).to_parquet(
                out_dir / ("d_%s_%s.parquet" % (pool, split)), index=False)
        report["probes"][pool] = rec

    # A combined arm-style parquet so the engine can read one file.
    for split in [s for s in ("val", "test") if s in ids]:
        frames = [pd.read_parquet(out_dir / ("d_%s_%s.parquet" % (p, split)))
                  for p in pools]
        for p, f in zip(pools, frames):
            f["pool"] = p
        pd.concat(frames, ignore_index=True).to_parquet(
            out_dir / ("%s.parquet" % split), index=False)
    report["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "probe_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=1, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())