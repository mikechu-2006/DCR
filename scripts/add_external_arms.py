#!/usr/bin/env python3
"""add_external_arms -- post-hoc / joint "+external" arms on top of existing scores.

Adds, to an existing per-chart score parquet:

  * D_ext2 / D_ext3 / D_ext4 / D_ext5
      post-hoc linear stacking of the fine-tuned D arm score with external
      chart-level signals, weights fitted by pairwise BT NLL on the calibration
      split (val for H4c P4, train for P2) and frozen for test.
      ext2 = [msd_overall, sunny_star]
      ext3 = ext2 + log_n          (log(1 + n_notes), crop-independent length proxy)
      ext4 = ext3 + od             (the project's legacy L3 external set)
      ext5 = ext4 + log_len        (log(hit_length in seconds))
  * cm3p_ext4 / d2v_ext4 / rules4 (joint refits, content heads fitted on TRAIN
      rows only with the ext4 feature set; rules4 = external-only)
  * P2 mode additionally adds cm3p_ext4_post / d2v_ext4_post / rules4
      (post-hoc stacking on the existing cm3p_ext / d2v_ext scores + ext4).

All fits use the exact pairwise Bradley-Terry NLL with L2 = 1e-3, features
z-scored over the fitting chart set.  Test rows are never used for any fit.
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

EXTSETS = {
    "ext2": ["msd", "sunny"],
    "ext3": ["msd", "sunny", "log_n"],
    "ext4": ["msd", "sunny", "log_n", "od"],
    "ext5": ["msd", "sunny", "log_n", "od", "log_len"],
    "ext_len": ["msd", "sunny", "log_len"],
    "ext_len_od": ["msd", "sunny", "log_len", "od"],
    "len_od_only": ["log_n", "log_len", "od"],
}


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


def sample_pairs(items, loss, groups, cap, rng):
    sizes = np.array([len(g) for g in groups], dtype=np.int64)
    c2 = sizes * (sizes - 1) // 2
    total = int(c2.sum())
    frac = cap / total
    ii, jj, yy = [], [], []
    for p in range(len(groups)):
        n = int(sizes[p]); m = int(c2[p])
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
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(yy), total


def fit_bt(X, ia, ib, y, lam, maxiter=300):
    M = X.shape[0]
    rows = np.arange(y.size)
    diff = sp.csr_matrix(
        (np.r_[np.ones(y.size, np.float32), -np.ones(y.size, np.float32)],
         (np.r_[rows, rows], np.r_[ib, ia])), shape=(y.size, M))
    n = float(y.size)

    def f(w):
        u = diff @ (X @ w.astype(np.float32)).astype(np.float64)
        nll = np.logaddexp(0.0, u) - y * u
        du = (expit(u) - y).astype(np.float64)
        g = diff.T @ du
        return float(nll.mean()) + lam * float(w @ w), (X.T @ g) / n + 2.0 * lam * w

    r = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-7, ftol=1e-12))
    return r.x, float(r.fun)


def load_ext(scores: pd.DataFrame, signals: Path, meta: Path) -> pd.DataFrame:
    charts = scores["beatmap_id"].to_numpy(np.int64)
    sig = pd.read_parquet(signals, columns=["beatmap_id", "msd_overall", "sunny_star",
                                            "od", "n_notes"])
    sig = sig.set_index("beatmap_id").reindex(charts)
    m = pd.read_csv(meta, usecols=["beatmap_id", "hit_length"])
    m = m.set_index("beatmap_id").reindex(charts)
    ext = pd.DataFrame(index=pd.RangeIndex(len(charts)))
    ext["msd"] = sig["msd_overall"].to_numpy(np.float64)
    ext["sunny"] = sig["sunny_star"].to_numpy(np.float64)
    ext["od"] = sig["od"].to_numpy(np.float64)
    ext["log_n"] = np.log1p(sig["n_notes"].to_numpy(np.float64))
    ext["log_len"] = np.log(m["hit_length"].to_numpy(np.float64))
    return ext


def zscore_fit(X: np.ndarray, rows: np.ndarray):
    mu = np.nanmean(X[rows], 0)
    sd = np.nanstd(X[rows], 0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    Z = (X - mu) / sd
    Z[~np.isfinite(Z)] = 0.0
    return Z.astype(np.float32), mu, sd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["p4", "p2"], required=True)
    ap.add_argument("--base-scores", type=Path, required=True)
    ap.add_argument("--split-table", type=Path, required=True)
    ap.add_argument("--calib-split", required=True)
    ap.add_argument("--signals", type=Path,
                    default=Path("data/processed/rank_signals_1k.parquet"))
    ap.add_argument("--meta", type=Path,
                    default=Path("data/processed/beatmap_meta_full.csv"))
    ap.add_argument("--cm3p", type=Path,
                    default=Path("data/processed/chart_content_cm3p_local.parquet"))
    ap.add_argument("--d2v", type=Path,
                    default=Path("data/processed/chart_content_d2v_a20d_prod.parquet"))
    ap.add_argument("--fit-pairs", type=int, default=2_000_000)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-content", action="store_true",
                    help="only refit post-hoc stacks (skip content/rules joint fits)")
    ap.add_argument("--only-ext", default="",
                    help="comma list of post-hoc external sets to fit (default: all)")
    ap.add_argument("--skip-rules", action="store_true",
                    help="skip the rules4 external-only fit")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    scores = pd.read_parquet(args.base_scores)
    charts = scores["beatmap_id"].to_numpy(np.int64)
    pos = {int(b): i for i, b in enumerate(charts)}
    M = len(charts)
    ext = load_ext(scores, args.signals, args.meta)
    names = list(ext.columns)
    E = ext[names].to_numpy(np.float32)
    print(f"[arms] charts={M} ext={names}", flush=True)

    split = pd.read_parquet(args.split_table,
                            columns=["player_id", "beatmap_id", "loss", "split"])
    split = split[split["beatmap_id"].isin(pos)].copy()
    split["row"] = split["beatmap_id"].map(pos).astype(np.int64)

    meta_out = {"fits": {}}
    new_cols = {}

    # ---------------------------------------------- post-hoc D stacks (P4 only)
    if args.mode == "p4":
        calib = split[split["split"] == args.calib_split]
        base = scores["D"].to_numpy(np.float64) if "D" in scores.columns else None
        if base is None:
            raise SystemExit("p4 mode needs a D column in --base-scores")
        wanted = {s for s in args.only_ext.split(",") if s}
        for eset, feats in EXTSETS.items():
            if wanted and eset not in wanted:
                continue
            X = np.column_stack([base] + [E[:, names.index(f)] for f in feats])
            ok = np.isfinite(X).all(1)
            calib_ok = (calib["split"] == args.calib_split) & calib["row"].map(
                lambda r: bool(ok[r])).to_numpy()
            cal = calib[calib_ok]
            rows = np.unique(cal["row"].to_numpy())
            Z, mu, sd = zscore_fit(X, rows)
            groups = [np.asarray(g) for g in cal.groupby("player_id", sort=False).indices.values()]
            ia, ib, y, total = sample_pairs(cal["row"].to_numpy(np.int64),
                                            cal["loss"].to_numpy(np.float64),
                                            groups, args.fit_pairs, rng)
            w, tr = fit_bt(Z, ia, ib, y, args.lam)
            d = (Z @ w.astype(np.float32)).astype(np.float64)
            col = f"D_{eset}"
            new_cols[col] = np.where(ok & np.isfinite(d), d, np.nan)
            meta_out["fits"][col] = {"kind": "posthoc_stack", "base": "D",
                                      "features": ["D"] + feats, "beta_weights": w.tolist(),
                                      "fit_nll": tr, "fit_comparisons": int(y.size),
                                      "fit_charts": int(len(rows)), "fit_split": args.calib_split}
            print(f"[D stack] {col:10s} n={y.size:,} train_nll={tr:.5f} w={np.round(w,3)}", flush=True)

    # ---------------------------------------------- joint content + external fits
    if args.skip_content:
        print("[arms] skipping content/rules joint fits", flush=True)
    content = {}
    for tag, path in (("cm3p", args.cm3p), ("d2v", args.d2v)):
        df = pd.read_parquet(path)
        if "checksum_ok" in df.columns:
            df = df[df["checksum_ok"]]
        ids = df["beatmap_id"].to_numpy(np.int64)
        C = np.stack(df["embedding"].to_numpy()).astype(np.float32)
        cmap = {int(b): i for i, b in enumerate(ids)}
        sel = np.array([cmap.get(int(b), -1) for b in charts])
        Cx = np.zeros((M, C.shape[1]), np.float32)
        have = sel >= 0
        Cx[have] = C[sel[have]]
        content[tag] = (Cx, have)

    train = split[split["split"] == "train"].copy()
    if args.skip_content:
        content = {}
    for tag, feats in ((( ) if args.skip_content else
                        (("cm3p", EXTSETS["ext4"]), ("d2v", EXTSETS["ext4"])))):
        Cx, have = content[tag]
        X = np.column_stack([Cx] + [E[:, names.index(f)] for f in feats])
        ok = have & np.isfinite(E[:, [names.index(f) for f in feats]]).all(1)
        rows = np.unique(train["row"].to_numpy())
        rows = rows[ok[rows]]
        Z, mu, sd = zscore_fit(X, rows)
        sub = train[train["row"].isin(set(rows.tolist()))]
        groups = [np.asarray(g) for g in sub.groupby("player_id", sort=False).indices.values()]
        ia, ib, y, total = sample_pairs(sub["row"].to_numpy(np.int64),
                                        sub["loss"].to_numpy(np.float64),
                                        groups, args.fit_pairs, rng)
        w, tr = fit_bt(Z, ia, ib, y, args.lam)
        d = (Z @ w.astype(np.float32)).astype(np.float64)
        col = f"{tag}_ext4"
        new_cols[col] = np.where(ok & np.isfinite(d), d, np.nan)
        meta_out["fits"][col] = {"kind": "content+ext", "content": tag,
                                  "features": feats, "weights": w.tolist(),
                                  "fit_nll": tr, "fit_comparisons": int(y.size),
                                  "fit_charts": int(len(rows)), "fit_split": "train"}
        print(f"[content] {col:10s} n={y.size:,} train_nll={tr:.5f}", flush=True)

    # external-only rules4 (both modes)
    if args.skip_rules:
        print("[arms] skipping rules4", flush=True)
    else:
        feats = EXTSETS["ext4"]
        X = E[:, [names.index(f) for f in feats]]
        ok = np.isfinite(X).all(1)
        rows = np.unique(train["row"].to_numpy())
        rows = rows[ok[rows]]
        Z, mu, sd = zscore_fit(X, rows)
        sub = train[train["row"].isin(set(rows.tolist()))]
        groups = [np.asarray(g) for g in sub.groupby("player_id", sort=False).indices.values()]
        ia, ib, y, total = sample_pairs(sub["row"].to_numpy(np.int64),
                                        sub["loss"].to_numpy(np.float64),
                                        groups, args.fit_pairs, rng)
        w, tr = fit_bt(Z, ia, ib, y, args.lam)
        d = (Z @ w.astype(np.float32)).astype(np.float64)
        new_cols["rules4"] = np.where(ok & np.isfinite(d), d, np.nan)
        meta_out["fits"]["rules4"] = {"kind": "external_only", "features": feats,
                                      "beta_weights": w.tolist(), "fit_nll": tr,
                                      "fit_comparisons": int(y.size), "fit_split": "train"}
        print(f"[rules]  rules4     n={y.size:,} train_nll={tr:.5f} w={np.round(w,3)}", flush=True)

    # ---------------------------------------------- P2 post-hoc stacks on content
    if args.mode == "p2":
        calib = split[split["split"] == args.calib_split]
        variants = (
            ("cm3p_ext", "cm3p_ext4_post", ["log_n", "od"]),
            ("cm3p_ext", "cm3p_ext_len_od_post", ["log_len", "od"]),
            ("d2v_ext", "d2v_ext4_post", ["log_n", "od"]),
            ("d2v_ext", "d2v_ext_len_od_post", ["log_len", "od"]),
        )
        for base_col, out_col, feats in variants:
            if base_col not in scores.columns:
                continue
            base = scores[base_col].to_numpy(np.float64)
            X = np.column_stack([base] + [E[:, names.index(f)] for f in feats])
            ok = np.isfinite(X).all(1)
            cal = calib[ok[calib["row"].to_numpy()]]
            rows = np.unique(cal["row"].to_numpy())
            Z, mu, sd = zscore_fit(X, rows)
            groups = [np.asarray(g) for g in cal.groupby("player_id", sort=False).indices.values()]
            ia, ib, y, total = sample_pairs(cal["row"].to_numpy(np.int64),
                                            cal["loss"].to_numpy(np.float64),
                                            groups, args.fit_pairs, rng)
            w, tr = fit_bt(Z, ia, ib, y, args.lam)
            d = (Z @ w.astype(np.float32)).astype(np.float64)
            new_cols[out_col] = np.where(ok & np.isfinite(d), d, np.nan)
            meta_out["fits"][out_col] = {"kind": "posthoc_stack", "base": base_col,
                                          "features": [base_col, "log_n", "od"],
                                          "beta_weights": w.tolist(), "fit_nll": tr,
                                          "fit_comparisons": int(y.size),
                                          "fit_split": args.calib_split}
            print(f"[P2 stack] {out_col:16s} train_nll={tr:.5f} w={np.round(w,3)}", flush=True)

    for col, v in new_cols.items():
        scores[col] = v
    scores.to_parquet(args.base_scores, index=False)
    meta_out.update({"base_scores": str(args.base_scores), "mode": args.mode,
                     "calib_split": args.calib_split,
                     "feature_definitions": {
                         "msd": "msd_overall", "sunny": "sunny_star",
                         "log_n": "log(1+n_notes)", "od": "od (0-10)",
                         "log_len": "log(hit_length seconds)"},
                     "note": "all fits use pairwise BT NLL + L2=1e-3; test rows never used"})
    Path(args.base_scores).with_suffix(".external.json").write_text(
        json.dumps(meta_out, indent=2) + "\n")
    print(f"[arms] updated {args.base_scores}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
