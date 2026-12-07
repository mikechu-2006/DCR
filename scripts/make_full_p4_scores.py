#!/usr/bin/env python
"""make_full_p4_scores -- build the unified full-P4 score table.

Output: results/unified/full_p4_s1/scores.parquet, one row per H4c s1 chart
(beatmap_id) and one float column per method (higher = harder):

  fixed signals   sunny, daniel, msd  (data/processed/rank_signals_1k.parquet)
                  star                (data/processed/beatmap_meta_full.csv)
  content heads   cm3p_linear, cm3p_ext, d2v_linear, d2v_ext
  rules baseline  rules = linear head on [msd, sunny] only (poster Sunny+MinaCalc)
  H4c 1M arms     A, C, D, Linear     (d_val + d_test merged per arm)
  H4c 300k arms   A_300k, C_300k, D_300k  (plus 1M D_record)

Content heads follow scripts/step2_cm3p_rank.py exactly:
  * fit only on H4c TRAIN rows whose chart has a frozen content embedding
    (val/test rows and val/test charts never enter the fit);
  * features z-scored over the TRAIN charts (per-dimension mean/std);
    *_ext appends msd_overall + sunny_star, z-scored over the same train charts;
  * objective is the exact aggregated Bradley-Terry NLL of docs/metrics.md
    (within-player pair counts n_ab / n_ba, ties 0.5/0.5), d = w . x;
  * L2 penalty lam * ||w||^2 with lam = 1e-3 (same convention as fit_linear).

The aggregated pair table is built with an int32/float32 equivalent of
dcr.rank_metrics.build_pair_table to keep peak memory manageable for the 546k
train rows.  A full fit on all ~36.9M within-player comparisons takes ~9 min
per head, so by default each content-head fit uses a uniform random subsample
of the train comparisons (--fit-pairs 4000000, seeded; every comparison kept
with probability cap/count).  The test metric always uses all test comparisons;
the cap only enters the content-head weight fit.  The fitted head is the same
L2-regularised logistic regression as scripts/step2_cm3p_rank.py:fit_linear.

The metric suite (scripts/rank_metric_suite.py) fits beta per convention on the
val split and freezes it for test; nothing in this file touches test scores for
fitting.

Example
-------
python scripts/make_full_p4_scores.py \
  --out results/unified/full_p4_s1/scores.parquet \
  --meta-out results/unified/full_p4_s1/scores_meta.json \
  --out-arms results/unified/full_p4_s1/scores_arms_1m.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from dcr import rank_metrics as rm  # noqa: E402

SPLIT_TABLE = "data/processed/step1_h4c_s1.parquet"
SIGNAL_TABLE = "data/processed/rank_signals_1k.parquet"
META_TABLE = "data/processed/beatmap_meta_full.csv"
CM3P_TABLE = "data/processed/chart_content_cm3p_local.parquet"
D2V_TABLE = "data/processed/chart_content_d2v_a20d_prod.parquet"

# arm score directories (d_val.parquet / d_test.parquet per arm)
ARMS_1M = {
    "A": "results/d2v_e1_e3/runs/h4c/shared/1m/A/s1",
    "C": "results/d2v_e1_e3/h4c/a20d/1m/C/s1",
    "D": "results/d2v_e1_e3/h4c/a20d/1m/D/s1",
    "Linear": "results/d2v_e1_e3/h4c/a20d/1m/Linear/s1",
}
ARMS_300K = {
    "A_300k": "results/d2v_e1_e3/runs/h4c/shared/300k/A/s1",
    "C_300k": "results/d2v_e1_e3/h4c/a20d/300k/C/s1",
    "D_300k": "results/d2v_e1_e3/h4c/a20d/300k/D/s1",
}
ARMS_EXTRA = {
    "D_record": "results/d2v_e1_e3/h4c/a20d/1m/D_record/s1",
}

SCORE_ORDER = [
    "sunny", "daniel", "msd", "star",
    "cm3p_linear", "cm3p_ext", "d2v_linear", "d2v_ext", "rules",
    "A", "C", "D", "Linear",
    "A_300k", "C_300k", "D_300k", "D_record",
]
ARMS_1M_ORDER = ["A", "C", "D", "Linear"]


# --------------------------------------------------------------------- fitting
def fit_linear(X: np.ndarray, tab: rm.PairTable, lam: float,
               maxiter: int = 400) -> tuple[np.ndarray, float]:
    """L2-regularised logistic regression on aggregated pair counts.

    Verbatim objective/convention of scripts/step2_cm3p_rank.py:fit_linear:
    NLL / N + lam * ||w||^2 with gradient X^T gd / N + 2 lam w.
    """
    if tab.n_pairs == 0:
        raise SystemExit("empty pair table")
    X = np.asarray(X, dtype=np.float64)
    M, D = X.shape
    ua, ub = tab.ua, tab.ub
    nab, nba = tab.n_ab, tab.n_ba
    N = float(tab.n_instances)

    def f(w):
        d = X @ w
        u = d[ub] - d[ua]
        s = expit(u)
        nll = -np.sum(nab * np.log(np.clip(s, 1e-15, 1.0))
                      + nba * np.log(np.clip(1.0 - s, 1e-15, 1.0)))
        du = -nab * (1.0 - s) + nba * s
        gd = (np.bincount(ua, weights=-du, minlength=M)
              + np.bincount(ub, weights=du, minlength=M))
        return nll / N + lam * float(w @ w), X.T @ gd / N + 2.0 * lam * w

    r = minimize(f, np.zeros(D), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-8, ftol=1e-12))
    w = r.x
    return w, float(rm.nll_counts(tab, X @ w) / tab.n_instances)


def build_pair_table_fast(groups, item, perf, n_items: int,
                          tie: str = "half", max_pairs: int | None = None,
                          seed: int = 0) -> tuple[rm.PairTable, dict]:
    """Memory-lean equivalent of dcr.rank_metrics.build_pair_table.

    Same semantics: ua < ub are chart indices; n_ab counts comparisons where
    ua beat ub (higher perf = better); ties split 0.5/0.5.  Keys are int32
    (n_items**2 < 2**31 for the H4c chart set) and y is float32.

    If max_pairs is set and the split has more within-player comparisons, each
    comparison is kept independently with probability max_pairs / total; the
    resulting pair counts are an unbiased uniform subsample of the training
    comparisons (used to keep the 546k-row / ~37M-pair fit tractable).
    """
    if tie not in ("half", "drop"):
        raise ValueError("tie must be 'half' or 'drop'")
    sizes = np.array([int(g.size) for g in groups], dtype=np.int64)
    total = int((sizes * (sizes - 1) // 2).sum())
    sample_prob, quota = 1.0, None
    if max_pairs is not None and total > int(max_pairs):
        sample_prob = float(max_pairs) / float(total)
        rng = np.random.default_rng(seed)
        quota = [int(rng.binomial(int(s * (s - 1) // 2), sample_prob))
                 for s in sizes]
    keys_list, ys_list = [], []
    n_ties = 0
    for gi, idx in enumerate(groups):
        l = int(idx.size)
        if l < 2:
            continue
        C = l * (l - 1) // 2
        if quota is not None:
            m = quota[gi]
            if m <= 0:
                continue
            if m < C:
                ii, jj = np.triu_indices(l, 1)
                take = rng.choice(C, size=m, replace=False)
                ii, jj = ii[take], jj[take]
            else:
                ii, jj = np.triu_indices(l, 1)
        else:
            ii, jj = np.triu_indices(l, 1)
        a = item[idx][ii]
        b = item[idx][jj]
        swap = a > b
        aa = np.minimum(a, b).astype(np.int64)
        bb = np.maximum(a, b).astype(np.int64)
        pa = perf[idx][ii]
        pb = perf[idx][jj]
        y = (pa > pb) ^ swap
        tie_mask = pa == pb
        n_ties += int(tie_mask.sum())
        if tie == "drop":
            keep = ~tie_mask
            aa, bb, y = aa[keep], bb[keep], y[keep]
            if aa.size == 0:
                continue
            w = y.astype(np.float32)
        else:
            w = np.where(tie_mask, 0.5, y.astype(np.float32)).astype(np.float32)
        keys_list.append((aa * n_items + bb).astype(np.int32))
        ys_list.append(w)
    if not keys_list:
        empty = rm.PairTable(np.zeros(0, np.int32), np.zeros(0, np.int32),
                             np.zeros(0), np.zeros(0), n_items, 0, n_ties)
        return empty, {"n_comparisons_full": total, "n_comparisons_fitted": 0,
                       "fit_pairs_cap": (None if max_pairs is None else int(max_pairs)),
                       "comparison_sample_prob": float(sample_prob),
                       "fit_seed": int(seed)}
    key = np.concatenate(keys_list)
    del keys_list
    y = np.concatenate(ys_list)
    del ys_list
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    y_s = y[order]
    del key, y, order
    u, start, cnt = np.unique(key_s, return_index=True, return_counts=True)
    del key_s
    wins = np.add.reduceat(y_s, start)
    del y_s
    ua = (u // n_items).astype(np.int32)
    ub = (u % n_items).astype(np.int32)
    table = rm.PairTable(ua, ub, wins.astype(np.float64),
                         (cnt - wins).astype(np.float64), int(u.size),
                         int(cnt.sum()), n_ties)
    info = {
        "n_comparisons_full": total,
        "n_comparisons_fitted": int(cnt.sum()),
        "fit_pairs_cap": (None if max_pairs is None else int(max_pairs)),
        "comparison_sample_prob": float(sample_prob),
        "fit_seed": int(seed),
    }
    return table, info


# ------------------------------------------------------------------------ load
def _load_content(path: Path) -> tuple[np.ndarray, np.ndarray, int, str]:
    """beatmap_id + (n_charts, dim) float32 embedding, filtering checksum_ok."""
    df = pd.read_parquet(path)
    col = "embedding"
    if col not in df.columns:
        for c in ("embedding", "element", "vector"):
            if c in df.columns:
                col = c
                break
    if col not in df.columns:
        raise SystemExit(f"{path}: no embedding column")
    n_bad = 0
    if "checksum_ok" in df.columns:
        ok = df["checksum_ok"].astype(bool).to_numpy()
        n_bad = int((~ok).sum())
        df = df.loc[ok]
    ids = df["beatmap_id"].to_numpy()
    X = np.stack(df[col].to_numpy()).astype(np.float32)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise SystemExit(f"{path}: bad embedding matrix")
    if pd.Index(ids).duplicated().any():
        raise SystemExit(f"{path}: duplicated beatmap_id")
    return ids, X, n_bad, col


def _encode_train(train: pd.DataFrame, map_idx: dict):
    item = train["beatmap_id"].map(map_idx).to_numpy(np.int32)
    perf = (-train["loss"].astype(np.float64)).to_numpy()
    p = train["player_id"].to_numpy()
    groups = [np.asarray(g) for g in pd.DataFrame({"p": p}).groupby("p", sort=False).indices.values()]
    return item, perf, groups


def _load_arms(paths: dict) -> tuple[dict[str, pd.Series], dict]:
    out, meta = {}, {}
    for name, rel in paths.items():
        parts = []
        for split in ("val", "test"):
            p = ROOT / rel / f"d_{split}.parquet"
            df = pd.read_parquet(p, columns=["beatmap_id", "d"])
            if df["beatmap_id"].duplicated().any():
                raise SystemExit(f"{p}: duplicated beatmap_id")
            if not np.isfinite(df["d"].to_numpy()).all():
                raise SystemExit(f"{p}: non-finite d")
            parts.append(df[["beatmap_id", "d"]])
        both = pd.concat(parts, ignore_index=True)
        if both["beatmap_id"].duplicated().any():
            raise SystemExit(f"{rel}: val/test chart overlap")
        out[name] = pd.Series(both["d"].to_numpy(np.float64),
                              index=both["beatmap_id"].to_numpy())
        meta[name] = {"dir": rel, "n_val_charts": int(parts[0].shape[0]),
                      "n_test_charts": int(parts[1].shape[0])}
    return out, meta


# ----------------------------------------------------------------------- heads
def build_content_heads(args, split_df: pd.DataFrame, step1_maps: np.ndarray):
    """Fit the four train-only content linear heads; return per-chart Series + diag."""
    sig = pd.read_parquet(ROOT / args.signal_table,
                          columns=["beatmap_id", "msd_overall", "sunny_star"]
                          ).set_index("beatmap_id")
    extra_names = ["msd_overall", "sunny_star"]
    specs = [
        ("cm3p", ROOT / args.cm3p_table,
         {"cm3p_linear": None, "cm3p_ext": extra_names}),
        ("d2v", ROOT / args.d2v_table,
         {"d2v_linear": None, "d2v_ext": extra_names}),
    ]
    heads: dict[str, pd.Series] = {}
    diag: dict[str, dict] = {}
    for tag, path, variants in specs:
        t0 = time.time()
        ids, C_raw, n_bad, col = _load_content(path)
        pos = pd.Index(ids).get_indexer(step1_maps)
        keep = pos >= 0
        maps = step1_maps[keep]
        C = C_raw[pos[keep]]
        map_idx = {int(m): i for i, m in enumerate(maps)}

        train = split_df[(split_df["split"] == "train")
                         & split_df["beatmap_id"].isin(map_idx)]
        if train.empty:
            raise SystemExit(f"{tag}: no train rows after content filter")
        item, perf, groups = _encode_train(train, map_idx)
        tab, samp = build_pair_table_fast(groups, item, perf, int(maps.size),
                                          tie=args.tie,
                                          max_pairs=args.fit_pairs,
                                          seed=args.fit_seed)
        train_chart_idx = np.unique(item)
        mu = C[train_chart_idx].mean(0)
        sd = C[train_chart_idx].std(0) + 1e-8
        Cs = ((C - mu) / sd).astype(np.float64)
        X_linear = Cs
        extra = sig.reindex(maps)
        if extra[extra_names].isna().any().any():
            raise SystemExit(f"{tag}: missing extra signals on content maps")
        E = extra[extra_names].to_numpy(np.float64)
        em = E[train_chart_idx].mean(0)
        es = E[train_chart_idx].std(0) + 1e-8
        E = (E - em) / es
        X_ext = np.hstack([Cs, E])
        print(f"[head:{tag}] maps={maps.size:,} train_rows={len(train):,} "
              f"train_players={len(groups):,} train_charts={train_chart_idx.size:,} "
              f"pair_table={tab.n_pairs:,} comparisons_full={samp['n_comparisons_full']:,} "
              f"comparisons_fitted={samp['n_comparisons_fitted']:,} "
              f"(p={samp['comparison_sample_prob']:.3f}) ties={tab.n_ties:,} "
              f"checksum_dropped={n_bad} build={time.time() - t0:.1f}s", flush=True)

        for name, extras in variants.items():
            X = X_linear if extras is None else X_ext
            tf = time.time()
            w, tr_nll = fit_linear(X, tab, args.lam)
            d = X @ w
            heads[name] = pd.Series(d, index=maps)
            diag[name] = {
                "embedding_table": str(path.relative_to(ROOT)),
                "embedding_col": col,
                "embedding_dim": int(C.shape[1]),
                "n_maps": int(maps.size),
                "n_train_rows": int(len(train)),
                "n_train_players": int(len(groups)),
                "n_train_charts": int(train_chart_idx.size),
                "n_pair_table_pairs": int(tab.n_pairs),
                "n_comparisons_full": int(samp["n_comparisons_full"]),
                "n_comparisons_fitted": int(tab.n_instances),
                "fit_pairs_cap": samp["fit_pairs_cap"],
                "comparison_sample_prob": samp["comparison_sample_prob"],
                "fit_seed": samp["fit_seed"],
                "n_ties": int(tab.n_ties),
                "n_checksum_dropped": n_bad,
                "features": "content" if extras is None else "content+msd_overall,sunny_star",
                "lam": float(args.lam),
                "train_nll_per_instance": float(tr_nll),
                "w_l2_norm": float(np.linalg.norm(w)),
                "fit_seconds": round(time.time() - tf, 2),
            }
            print(f"  [head:{name}] train_nll={tr_nll:.6f} |w|={np.linalg.norm(w):.4f} "
                  f"fit={time.time() - tf:.1f}s", flush=True)
        del tab, X_linear, X_ext, Cs, C_raw

    # ---------------------------------------------------- poster rules baseline
    # d = v' [z(msd), z(sunny)] only, same train-only pair-count BT fit.
    t0 = time.time()
    pos = pd.Index(sig.index.to_numpy()).get_indexer(step1_maps)
    keep = pos >= 0
    maps_r = step1_maps[keep]
    map_idx_r = {int(m): i for i, m in enumerate(maps_r)}
    train_r = split_df[(split_df["split"] == "train")
                       & split_df["beatmap_id"].isin(map_idx_r)]
    item_r, perf_r, groups_r = _encode_train(train_r, map_idx_r)
    tab_r, samp_r = build_pair_table_fast(groups_r, item_r, perf_r,
                                          int(maps_r.size), tie=args.tie,
                                          max_pairs=args.fit_pairs,
                                          seed=args.fit_seed)
    tci_r = np.unique(item_r)
    E = sig.reindex(maps_r)[extra_names].to_numpy(np.float64)
    em = E[tci_r].mean(0)
    es = E[tci_r].std(0) + 1e-8
    E = (E - em) / es
    w, tr_nll = fit_linear(E, tab_r, args.lam)
    heads["rules"] = pd.Series(E @ w, index=maps_r)
    diag["rules"] = {
        "embedding_table": None,
        "embedding_col": None,
        "embedding_dim": 0,
        "n_maps": int(maps_r.size),
        "n_train_rows": int(len(train_r)),
        "n_train_players": int(len(groups_r)),
        "n_train_charts": int(tci_r.size),
        "n_pair_table_pairs": int(tab_r.n_pairs),
        "n_comparisons_full": int(samp_r["n_comparisons_full"]),
        "n_comparisons_fitted": int(tab_r.n_instances),
        "fit_pairs_cap": samp_r["fit_pairs_cap"],
        "comparison_sample_prob": samp_r["comparison_sample_prob"],
        "fit_seed": samp_r["fit_seed"],
        "n_ties": int(tab_r.n_ties),
        "n_checksum_dropped": 0,
        "features": "msd_overall,sunny_star (z-scored over train charts)",
        "lam": float(args.lam),
        "train_nll_per_instance": float(tr_nll),
        "w_l2_norm": float(np.linalg.norm(w)),
        "fit_seconds": round(time.time() - t0, 2),
    }
    print(f"  [head:rules] train_nll={tr_nll:.6f} |w|={np.linalg.norm(w):.4f} "
          f"fit={diag['rules']['fit_seconds']:.1f}s", flush=True)
    return heads, diag


# ------------------------------------------------------------------------ main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-table", default=SPLIT_TABLE)
    ap.add_argument("--signal-table", default=SIGNAL_TABLE)
    ap.add_argument("--meta-table", default=META_TABLE)
    ap.add_argument("--cm3p-table", default=CM3P_TABLE)
    ap.add_argument("--d2v-table", default=D2V_TABLE)
    ap.add_argument("--lam", type=float, default=1e-3,
                    help="L2 penalty on w (same convention as fit_linear)")
    ap.add_argument("--fit-pairs", type=int, default=4_000_000,
                    help="uniform cap on within-player TRAIN comparisons used to fit "
                         "the content heads (full H4c train = ~36.9M); 0 = no cap")
    ap.add_argument("--fit-seed", type=int, default=0,
                    help="seed for the comparison subsample (content heads only)")
    ap.add_argument("--tie", default="half", choices=["half", "drop"])
    ap.add_argument("--out", default="results/unified/full_p4_s1/scores.parquet")
    ap.add_argument("--meta-out", default=None,
                    help="optional JSON with coverage and content-head diagnostics")
    ap.add_argument("--out-arms", default=None,
                    help="optional parquet with beatmap_id + A,C,D,Linear only")
    ap.add_argument("--skip-content", action="store_true",
                    help="debug: skip the train-only content-head fits")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.fit_pairs is not None and int(args.fit_pairs) <= 0:
        args.fit_pairs = None  # explicit no cap
    t0 = time.time()
    split_df = pd.read_parquet(ROOT / args.split_table,
                               columns=["player_id", "beatmap_id", "loss", "split"])
    counts = split_df["split"].value_counts().to_dict()
    print(f"[split] {counts}", flush=True)
    step1_maps = np.sort(split_df["beatmap_id"].unique())
    universe = step1_maps
    print(f"[universe] {universe.size:,} H4c s1 charts", flush=True)

    cols: dict[str, pd.Series] = {}

    # ---------------------------------------------------------- fixed signals
    sig = pd.read_parquet(ROOT / args.signal_table,
                          columns=["beatmap_id", "sunny_star", "daniel_star", "msd_overall"]
                          ).set_index("beatmap_id")
    cols["sunny"] = pd.Series(sig["sunny_star"].to_numpy(np.float64),
                              index=sig.index.to_numpy())
    cols["daniel"] = pd.Series(sig["daniel_star"].to_numpy(np.float64),
                               index=sig.index.to_numpy())
    cols["msd"] = pd.Series(sig["msd_overall"].to_numpy(np.float64),
                            index=sig.index.to_numpy())
    meta = pd.read_csv(ROOT / args.meta_table, usecols=["beatmap_id", "star"])
    if meta["beatmap_id"].duplicated().any():
        raise SystemExit("beatmap_meta_full: duplicated beatmap_id")
    cols["star"] = pd.Series(meta["star"].to_numpy(np.float64),
                             index=meta["beatmap_id"].to_numpy())
    print(f"[fixed] signals={sig.shape[0]:,} charts, meta={meta.shape[0]:,} charts",
          flush=True)

    # ----------------------------------------------------------- content heads
    content_diag = {}
    if not args.skip_content:
        heads, content_diag = build_content_heads(args, split_df, step1_maps)
        cols.update(heads)

    # ------------------------------------------------------------------ arms
    arm_paths = {}
    arm_paths.update(ARMS_1M)
    arm_paths.update(ARMS_300K)
    arm_paths.update(ARMS_EXTRA)
    x = split_df["split"]
    arms, arm_meta = _load_arms(arm_paths)
    cols.update(arms)
    print(f"[arms] " + ", ".join(f"{k}({len(v)} charts)" for k, v in arms.items()),
          flush=True)

    # --------------------------------------------------------------- assemble
    scores = pd.DataFrame({"beatmap_id": universe})
    active = [c for c in SCORE_ORDER if c in cols]
    if not args.skip_content:
        missing = [c for c in SCORE_ORDER if c not in cols]
        if missing:
            raise SystemExit(f"missing columns: {missing}")
    for name in active:
        s = cols[name]
        scores[name] = scores["beatmap_id"].map(s)

    # coverage by split (finite score charts / charts in split)
    cov = {}
    for split in ("train", "val", "test"):
        ids = np.unique(split_df.loc[x == split, "beatmap_id"].to_numpy())
        n = int(ids.size)
        cov[split] = {"n_charts": n}
        for name in active:
            cov[split][name] = int(np.isfinite(scores.set_index("beatmap_id")
                                               .reindex(ids)[name].to_numpy()).sum())

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out, index=False)
    print(f"[write] {out}  rows={len(scores)} cols={len(scores.columns)}", flush=True)

    if args.out_arms:
        auto = ROOT / args.out_arms
        auto.parent.mkdir(parents=True, exist_ok=True)
        scores[["beatmap_id"] + ARMS_1M_ORDER].to_parquet(auto, index=False)
        print(f"[write] {auto} (arms only)", flush=True)

    if args.meta_out:
        mo = ROOT / args.meta_out
        mo.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "generated_by": "scripts/make_full_p4_scores.py",
            "split_table": args.split_table,
            "split_counts": {k: int(v) for k, v in counts.items()},
            "n_charts_universe": int(universe.size),
            "lam": float(args.lam),
            "tie": args.tie,
            "content_fit_pairs_cap": (None if args.fit_pairs is None
                                      else int(args.fit_pairs)),
            "content_fit_seed": int(args.fit_seed),
            "content_heads": content_diag,
            "arms": arm_meta,
            "coverage_by_split": cov,
            "note": ("content heads fitted on H4c train rows only; features z-scored "
                     "over train charts; no val/test row is used in any fit. Each "
                     "content-head fit uses a uniform random subsample of the train "
                     "within-player comparisons (content_fit_pairs_cap; probability "
                     "comparison_sample_prob) when the full count exceeds the cap; "
                     "the test metric still uses all test comparisons."),
            "elapsed_seconds": round(time.time() - t0, 1),
        }
        mo.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"[write] {mo}", flush=True)

    print(f"[done] {time.time() - t0:.1f}s", flush=True)
    for split in ("val", "test"):
        print(f"  {split}: " + ", ".join(
            f"{n}={cov[split][n]}/{cov[split]['n_charts']}" for n in active),
            flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
