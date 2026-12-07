#!/usr/bin/env python
"""make_full_p2_scores -- P2 (new chart) scores for the full dataset, CPU only.

Protocol (same idea as docs/p4_multiseed.md P2, scaled to the full union):
  * train/test is a pair-random 70/30 split of the full pairbest table
    (scripts/step1_pairbest_resplit.py), so players overlap train and test;
  * charts are split into K disjoint folds (greedy min-load on train rows);
  * for fold k the linear head is fitted on TRAIN rows whose charts are outside
    fold k, then used to score every chart in fold k.  Each chart is therefore
    scored by a model that never saw it in training.  Test rows are never used
    for fitting.
  * the linear probe minimises the exact within-player Bradley-Terry NLL with
    L2; features are z-scored over train charts.  Fitting uses a uniform sample
    of train comparisons (--fit-pairs) via a sparse pair-difference operator,
    so memory stays low on the full table.

The output signal columns feed scripts/rank_metric_suite.py.  The H4c/E1-like
end-to-end encoders cannot be evaluated under P2 without GPU retraining, so this
script only covers fixed signals + frozen-content linear probes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit

LOG2 = float(np.log(2.0))


def decode_offsets(n: int, offsets: np.ndarray):
    edge = 2 * n - 1
    disc = edge * edge - 8 * offsets.astype(np.float64)
    i = ((edge - np.sqrt(disc)) / 2.0).astype(np.int64)
    while True:
        before = i * (2 * n - i - 1) // 2
        bad = before > offsets
        if not bad.any():
            break
        i[bad] -= 1
    before = i * (2 * n - i - 1) // 2
    j = i + 1 + offsets - before
    return i, j


def load_content(path: Path):
    df = pd.read_parquet(path)
    if "checksum_ok" in df.columns:
        df = df[df["checksum_ok"]]
    col = None
    for c in ("embedding", "element", "vector"):
        if c in df.columns:
            col = c
            break
    if col is None:
        raise SystemExit(f"{path}: no embedding column")
    ids = df["beatmap_id"].to_numpy(np.int64)
    X = np.stack(df[col].to_numpy()).astype(np.float32)
    order = np.argsort(ids, kind="stable")
    return ids[order], X[order]


def chart_folds(loads: np.ndarray, k: int) -> np.ndarray:
    fold = np.empty(len(loads), dtype=np.int64)
    fill = np.zeros(k, dtype=np.float64)
    for idx in np.argsort(-loads, kind="stable"):
        f = int(np.argmin(fill))
        fold[idx] = f
        fill[f] += float(loads[idx])
    return fold


def sample_pairs(items, loss, groups, cap: int, rng):
    """Uniform-over-comparisons sample; returns chart i, chart j, y, total."""
    sizes = np.array([len(g) for g in groups], dtype=np.int64)
    c2 = sizes * (sizes - 1) // 2
    total = int(c2.sum())
    if total == 0:
        raise SystemExit("no train comparisons to fit on")
    frac = cap / total
    ii, jj, yy = [], [], []
    for p in range(len(groups)):
        n = int(sizes[p])
        m = int(c2[p])
        if m == 0:
            continue
        take = min(m, max(1, int(round(m * frac))))
        off = np.sort(rng.choice(m, size=take, replace=False))
        a, b = decode_offsets(n, off)
        idx = groups[p]
        ia, ib = items[idx[a]], items[idx[b]]
        la, lb = loss[idx[a]], loss[idx[b]]
        y = np.where(la < lb, 1.0, np.where(la == lb, 0.5, 0.0))
        ii.append(ia.astype(np.int32)); jj.append(ib.astype(np.int32))
        yy.append(y.astype(np.float32))
    return (np.concatenate(ii), np.concatenate(jj), np.concatenate(yy), total)


def fit_bt_sparse(X: np.ndarray, ia: np.ndarray, ib: np.ndarray,
                  y: np.ndarray, lam: float, maxiter: int = 200):
    M = X.shape[0]
    rows = np.arange(y.size)
    diff = sp.csr_matrix(
        (np.r_[np.ones(y.size, np.float32), -np.ones(y.size, np.float32)],
         (np.r_[rows, rows], np.r_[ib, ia])), shape=(y.size, M))
    n = float(y.size)

    def f(w):
        pred = X @ w.astype(np.float32)
        u = diff @ pred.astype(np.float64)
        nll = np.logaddexp(0.0, u) - y * u
        s = expit(u)
        du = (s - y).astype(np.float64)
        g = diff.T @ du
        return (float(nll.mean()) + lam * float(w @ w),
                (X.T @ g) / n + 2.0 * lam * w)

    r = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-7, ftol=1e-12))
    return r.x, float(r.fun)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-table", type=Path,
                    default=Path("data/processed/step1_full_pairbest_p2_s1.parquet"))
    ap.add_argument("--cm3p", type=Path,
                    default=Path("data/processed/chart_content_cm3p_local.parquet"))
    ap.add_argument("--d2v", type=Path,
                    default=Path("data/processed/chart_content_d2v_a20d_prod.parquet"))
    ap.add_argument("--signals", type=Path,
                    default=Path("data/processed/rank_signals_1k.parquet"))
    ap.add_argument("--meta", type=Path,
                    default=Path("data/processed/beatmap_meta_full.csv"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fit-pairs", type=int, default=2_000_000)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)

    split = pd.read_parquet(args.split_table,
                            columns=["player_id", "beatmap_id", "loss", "split"])
    split = split[split["split"].isin(["train", "test"])].copy()
    print(f"[p2] rows train={int((split.split=='train').sum()):,} "
          f"test={int((split.split=='test').sum()):,}", flush=True)

    cm_ids, C_cm = load_content(args.cm3p)
    dv_ids, C_dv = load_content(args.d2v)
    sig = pd.read_parquet(args.signals,
                          columns=["beatmap_id", "sunny_star", "daniel_star", "msd_overall"])
    meta = pd.read_csv(args.meta, usecols=["beatmap_id", "star"])

    common = np.intersect1d(np.intersect1d(cm_ids, dv_ids),
                            split["beatmap_id"].unique())
    cm_pos = {int(b): i for i, b in enumerate(cm_ids)}
    dv_pos = {int(b): i for i, b in enumerate(dv_ids)}
    cm_sel = np.array([cm_pos[int(b)] for b in common], dtype=np.int64)
    dv_sel = np.array([dv_pos[int(b)] for b in common], dtype=np.int64)
    C_cm = C_cm[cm_sel]
    C_dv = C_dv[dv_sel]
    cid2row = {int(b): i for i, b in enumerate(common)}
    M = len(common)
    print(f"[p2] content charts used: {M:,}", flush=True)

    sig = sig.set_index("beatmap_id").reindex(common)
    meta = meta.set_index("beatmap_id").reindex(common)
    ext = np.column_stack([
        sig["msd_overall"].to_numpy(np.float64),
        sig["sunny_star"].to_numpy(np.float64),
    ]).astype(np.float32)
    fixed = {"sunny": sig["sunny_star"].to_numpy(np.float64),
             "daniel": sig["daniel_star"].to_numpy(np.float64),
             "msd": sig["msd_overall"].to_numpy(np.float64),
             "star": meta["star"].to_numpy(np.float64)}

    train_mask = split["split"] == "train"
    chart_load = (pd.Series(split.loc[train_mask, "beatmap_id"].to_numpy())
                  .value_counts().reindex(common).fillna(0).to_numpy())
    fold = chart_folds(chart_load, args.folds)
    print(f"[p2] chart fold sizes: {np.bincount(fold, minlength=args.folds).tolist()}", flush=True)

    split["chart_row"] = split["beatmap_id"].map(cid2row)
    split = split.loc[split["chart_row"].notna()].copy()
    split["chart_row"] = split["chart_row"].astype(np.int64)
    split["fold"] = fold[split["chart_row"].to_numpy()]
    train = split[split["split"] == "train"]

    train_charts = np.unique(train["chart_row"].to_numpy())
    mu_cm = C_cm[train_charts].mean(0); sd_cm = C_cm[train_charts].std(0); sd_cm[sd_cm == 0] = 1
    mu_dv = C_dv[train_charts].mean(0); sd_dv = C_dv[train_charts].std(0); sd_dv[sd_dv == 0] = 1
    finite_ext = np.isfinite(ext[train_charts]).all(0)
    mu_ext = np.nanmean(ext[train_charts], 0); sd_ext = np.nanstd(ext[train_charts], 0)
    sd_ext[~finite_ext | (sd_ext == 0)] = 1
    Z_cm = np.where(np.isfinite((C_cm - mu_cm) / sd_cm), (C_cm - mu_cm) / sd_cm, 0.0).astype(np.float32)
    Z_dv = np.where(np.isfinite((C_dv - mu_dv) / sd_dv), (C_dv - mu_dv) / sd_dv, 0.0).astype(np.float32)
    Z_ext = np.where(np.isfinite((ext - mu_ext) / sd_ext), (ext - mu_ext) / sd_ext, 0.0).astype(np.float32)
    configs = {"cm3p_linear": Z_cm, "cm3p_ext": np.hstack([Z_cm, Z_ext]),
               "d2v_linear": Z_dv, "d2v_ext": np.hstack([Z_dv, Z_ext])}
    signals = {name: np.full(M, np.nan, dtype=np.float64) for name in configs}

    for k in range(args.folds):
        keep = (split["split"].to_numpy() == "train") & (split["fold"].to_numpy() != k)
        sub = split.loc[keep]
        items_k = sub["chart_row"].to_numpy(np.int64)
        loss_k = sub["loss"].to_numpy(np.float64)
        groups = [np.asarray(g) for g in sub.groupby("player_id", sort=False).indices.values()]
        ia, ib, y, total = sample_pairs(items_k, loss_k, groups, args.fit_pairs, rng)
        print(f"[fold {k}] train pairs total={total:,} fit sample={y.size:,}", flush=True)
        held = np.flatnonzero(fold == k)
        for name, X in configs.items():
            w, tr = fit_bt_sparse(X, ia, ib, y, args.lam)
            d = (X @ w.astype(np.float32)).astype(np.float64)
            signals[name][held] = d[held]
            print(f"[fold {k}] {name:12s} train_nll={tr:.5f}", flush=True)
        del ia, ib, y

    out = pd.DataFrame({"beatmap_id": common})
    for name in signals:
        out[name] = signals[name]
    for name, v in fixed.items():
        out[name] = v
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    meta_out = {
        "split_table": str(args.split_table),
        "n_charts": int(M),
        "folds": int(args.folds),
        "fit_pairs_cap": int(args.fit_pairs),
        "lam": args.lam,
        "columns": [c for c in out.columns if c != "beatmap_id"],
        "finite": {c: int(np.isfinite(out[c]).sum()) for c in out.columns if c != "beatmap_id"},
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    print(f"[p2] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
