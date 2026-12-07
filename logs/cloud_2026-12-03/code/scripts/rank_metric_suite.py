#!/usr/bin/env python
"""rank_metric_suite -- one consistent rank metric table for per-chart scores.

For every score column (a proposed per-chart difficulty, higher = harder) this
suite reports, on the same test rows:

  * pairwise Bradley-Terry NLL under three equal-weight conventions
      pair   : every comparison weighs the same
      record : every (player segment, chart) record weighs the same
      macro  : every player segment weighs the same
  * the scale beta of the sigmoid q = sigmoid(beta * (d_j - d_i)), fitted on an
    independent calibration split (train or val) under the *same* convention,
    then frozen for the test evaluation
  * per-player Spearman (d vs loss), l-weighted by the number of charts played,
    plus macro / Fisher-z summaries.

The raw d values are never re-scaled on the test set: the beta fitted on the
calibration split is the only scale parameter.  A diagnostic NLL at beta = 1 is
also reported so the size of the scale correction is visible.

Inputs
------
--split-table : step1 parquet with player_id/beatmap_id/loss/split
--scores      : parquet with beatmap_id + one column per score
--calib-split : 'train' or 'val' (must exist in the split table)
--test-split  : 'test' (or any split)

Example
-------
python scripts/rank_metric_suite.py \
  --split-table data/processed/step1_h4c_s1.parquet \
  --calib-split val --test-split test \
  --scores results/unified/full_p4_s1/scores.parquet \
  --out results/unified/full_p4_s1/metrics.json \
  --out-csv results/unified/full_p4_s1/metrics.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from math import fsum

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import rankdata

LOG2 = float(np.log(2.0))
CONVENTIONS = ("pair", "record", "macro")


# --------------------------------------------------------------------- helpers
def _chart_pairs(n: int):
    """All unordered pair indices of an n-row block (i < j)."""
    return np.triu_indices(n, 1)


def _decode_pair_offsets(n: int, offsets: np.ndarray):
    """Map linear upper-triangle offsets 0..C(n,2)-1 to (i, j) with i < j."""
    edge = 2 * n - 1
    disc = edge * edge - 8 * offsets.astype(np.float64)
    i = ((edge - np.sqrt(disc)) / 2.0).astype(np.int64)
    # guard against float round-off at the boundary
    while True:
        before = i * (2 * n - i - 1) // 2
        bad = before > offsets
        if not bad.any():
            break
        i[bad] -= 1
    before = i * (2 * n - i - 1) // 2
    j = i + 1 + offsets - before
    return i, j


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = rankdata(a)
    rb = rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = float(np.sqrt(np.dot(ra, ra) * np.dot(rb, rb)))
    return float(np.dot(ra, rb) / den) if den > 0.0 else float("nan")


def _encode(df: pd.DataFrame, chart_index: pd.Series):
    item = chart_index.reindex(df["beatmap_id"].to_numpy())
    ok = item.notna().to_numpy()
    df = df.loc[ok]
    item = item.to_numpy()[ok].astype(np.int64)
    loss = df["loss"].to_numpy(np.float64)
    groups = [np.asarray(g) for g in df.groupby("player_id", sort=False).indices.values()]
    return item, loss, groups


def _fit_beta(dz: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, bool]:
    """MLE of beta >= 0 for q = sigmoid(beta * dz); returns (beta, at_bound)."""
    if dz.size == 0:
        return 0.0, False

    def deriv(beta: float) -> float:
        return float(np.dot(w, (expit(beta * dz) - y) * dz))

    if deriv(0.0) >= 0.0:
        return 0.0, False
    lo, hi = 1e-9, 1.0
    while hi < 1e3 and deriv(hi) <= 0.0:
        hi *= 2.0
    if deriv(hi) <= 0.0:
        return 1e3, True
    return float(brentq(deriv, lo, hi, xtol=1e-10, rtol=1e-12, maxiter=300)), False


def _sample_calibration(item, loss, groups, cap: int, rng):
    """Sample within-player pairs.

    Returns (player_idx, row_i, row_j, y, scale, player_sizes, player_pair_counts)
    where row_i / row_j are global row positions into the encoded arrays.
    """
    sizes = np.array([len(g) for g in groups], dtype=np.int64)
    c2 = sizes * (sizes - 1) // 2
    total = int(c2.sum())
    eligible = np.flatnonzero(c2 > 0)
    if total == 0:
        raise SystemExit("calibration split has no eligible comparisons")
    if total <= cap:
        quota = None
    else:
        quota = max(1, int(np.ceil(cap / max(1, eligible.size))))
    pi, ii, jj, yy, ww = [], [], [], [], []
    for p in eligible:
        n = int(sizes[p])
        m = int(c2[p])
        take = m if quota is None else min(m, quota)
        if take == m:
            i, j = _chart_pairs(n)
        else:
            off = np.sort(rng.choice(m, size=take, replace=False))
            i, j = _decode_pair_offsets(n, off)
        idx = groups[p]
        gi = idx[i].astype(np.int32)
        gj = idx[j].astype(np.int32)
        li, lj = loss[gi], loss[gj]
        y = np.where(li < lj, 1.0, np.where(li == lj, 0.5, 0.0))
        pi.append(np.full(take, p, dtype=np.int32))
        ii.append(gi); jj.append(gj)
        yy.append(y.astype(np.float32))
        ww.append(np.full(take, m / take, dtype=np.float32))  # design scale
    return (np.concatenate(pi), np.concatenate(ii), np.concatenate(jj),
            np.concatenate(yy), np.concatenate(ww), sizes, c2)


def _convention_weights(conv: str, player_idx, sizes, c2, n_players):
    if conv == "pair":
        return np.ones(player_idx.size, dtype=np.float64)
    l = sizes[player_idx].astype(np.float64)
    c = c2[player_idx].astype(np.float64)
    if conv == "record":
        return l / c
    if conv == "macro":
        return 1.0 / (n_players * c)
    raise ValueError(conv)


def _nll_terms(dz: np.ndarray, y: np.ndarray, beta: float):
    z = beta * dz
    return np.logaddexp(0.0, z) - y * z


# ------------------------------------------------------------------------ main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-table", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--calib-split", default="train")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, default=None)
    ap.add_argument("--min-l", type=int, default=10,
                    help="minimum charts for per-player Spearman (docs/metrics.md §5)")
    ap.add_argument("--calib-pairs", type=int, default=5_000_000,
                    help="cap on sampled calibration comparisons")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta1-diagnostic", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--common", action="store_true",
                    help="evaluate every score column on charts all columns can score")
    ap.add_argument("--label-column", default=None,
                    help="optional boolean column to filter rows before encoding")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)

    scores = pd.read_parquet(args.scores)
    if "beatmap_id" not in scores.columns:
        raise SystemExit("--scores needs a beatmap_id column")
    score_cols = [c for c in scores.columns if c != "beatmap_id"]
    if not score_cols:
        raise SystemExit("--scores has no score columns")
    if scores["beatmap_id"].duplicated().any():
        raise SystemExit("--scores has duplicated beatmap_id")
    scores = scores.sort_values("beatmap_id").reset_index(drop=True)
    chart_index = pd.Series(np.arange(len(scores), dtype=np.int64),
                            index=scores["beatmap_id"].to_numpy())
    score_mat = {c: scores[c].to_numpy(np.float64) for c in score_cols}

    cols = ["player_id", "beatmap_id", "loss", "split"]
    df = pd.read_parquet(args.split_table, columns=cols)
    if args.label_column:
        df = df[df[args.label_column]]
    calib = df[df["split"] == args.calib_split].copy()
    test = df[df["split"] == args.test_split].copy()
    if calib.empty:
        raise SystemExit(f"no rows for calib split '{args.calib_split}'")
    if test.empty:
        raise SystemExit(f"no rows for test split '{args.test_split}'")

    if args.common:
        # keep only charts that every score column can score (finite value)
        keep_mask = np.ones(len(scores), dtype=bool)
        for c in score_cols:
            keep_mask &= np.isfinite(score_mat[c])
        keep = set(scores.loc[keep_mask, "beatmap_id"].tolist())
        test = test[test["beatmap_id"].isin(keep)]
        calib = calib[calib["beatmap_id"].isin(keep)]
        print(f"[suite] common chart set: {len(keep)} charts", flush=True)

    # ---------------------------------------------------------------- preview
    print(f"[suite] calibration={args.calib_split} rows={len(calib):,} "
          f"test={args.test_split} rows={len(test):,}", flush=True)

    # ----------------------------------------------------------- calibration
    item_c, loss_c, groups_c = _encode(calib, chart_index)
    (pidx, ii, jj, yy, wscale, sizes_c, c2_c) = _sample_calibration(
        item_c, loss_c, groups_c, args.calib_pairs, rng)
    print(f"[suite] calibration comparisons used: {yy.size:,} "
          f"(players {len(groups_c):,})", flush=True)
    n_players_cal = len(sizes_c)

    betas: dict[str, dict[str, float]] = {}
    bound: dict[str, dict[str, bool]] = {}
    for name in score_cols:
        sc = score_mat[name]
        d = sc[item_c]
        ok = np.isfinite(d)
        dz = d[jj] - d[ii]
        keep = ok[ii] & ok[jj]
        betas[name] = {}
        bound[name] = {}
        for conv in CONVENTIONS:
            w = _convention_weights(conv, pidx, sizes_c, c2_c, n_players_cal) * wscale
            b, at_bound = _fit_beta(dz[keep], yy[keep], w[keep])
            betas[name][conv] = b
            bound[name][conv] = at_bound

    # ------------------------------------------------------------------ test
    item_t, loss_t, groups_t = _encode(test, chart_index)
    n_players_all = len(groups_t)
    acc = {name: {conv: {"sum": 0.0, "den": 0.0, "macro": 0.0, "n": 0,
                         "npairs": 0}
                  for conv in CONVENTIONS} for name in score_cols}
    acc_b1 = {name: {conv: {"sum": 0.0, "den": 0.0, "macro": 0.0, "n": 0}
                     for conv in CONVENTIONS} for name in score_cols}
    sp = {name: {"num": 0.0, "mac": 0.0, "fz": 0.0, "w": 0.0, "n": 0,
                 "ls": 0.0} for name in score_cols}
    ties = 0
    pairs_total = 0
    used_players = {name: 0 for name in score_cols}
    used_records = {name: 0 for name in score_cols}

    t_flat_i, t_flat_j = [], []
    for idx in groups_t:
        if idx.size < 2:
            continue
        i, j = _chart_pairs(int(idx.size))
        li, lj = loss_t[idx[i]], loss_t[idx[j]]
        y = np.where(li < lj, 1.0, np.where(li == lj, 0.5, 0.0))
        ties += int(np.count_nonzero(li == lj))
        pairs_total += int(y.size)
        n = idx.size
        c2 = n * (n - 1) / 2.0
        for name in score_cols:
            sc = score_mat[name]
            d = sc[item_t[idx]]
            ok = np.isfinite(d)
            used_records[name] += int(ok.sum())
            keep = ok[i] & ok[j]
            dz = d[j][keep] - d[i][keep]
            yk = y[keep]
            if dz.size == 0:
                continue
            used_players[name] += 1
            for conv in CONVENTIONS:
                b = betas[name][conv]
                acc[name][conv]["npairs"] += int(dz.size)
                losses = _nll_terms(dz, yk, b)
                s = float(losses.sum())
                a = acc[name][conv]
                if conv == "pair":
                    a["sum"] += s; a["den"] += dz.size
                elif conv == "record":
                    a["sum"] += n * (s / dz.size); a["den"] += n
                else:
                    a["macro"] += s / dz.size; a["n"] += 1
                if args.beta1_diagnostic:
                    losses1 = _nll_terms(dz, yk, 1.0)
                    s1 = float(losses1.sum())
                    a1 = acc_b1[name][conv]
                    if conv == "pair":
                        a1["sum"] += s1; a1["den"] += dz.size
                    elif conv == "record":
                        a1["sum"] += n * (s1 / dz.size); a1["den"] += n
                    else:
                        a1["macro"] += s1 / dz.size; a1["n"] += 1
            if ok.sum() >= args.min_l:
                rho = _spearman(d[ok], loss_t[idx][ok])
                if np.isfinite(rho):
                    l = float(ok.sum())
                    sp[name]["num"] += l * rho
                    sp[name]["mac"] += rho
                    sp[name]["fz"] += max(l - 3.0, 1e-9) * np.arctanh(np.clip(rho, -0.999999, 0.999999))
                    sp[name]["w"] += l
                    sp[name]["ls"] += max(l - 3.0, 1e-9)
                    sp[name]["n"] += 1
    # chart coverage from score table itself
    chart_cov = {}
    test_chart_ids = np.unique(test["beatmap_id"].to_numpy())
    for name in score_cols:
        sc = score_mat[name]
        ci = chart_index.reindex(test_chart_ids)
        ok = ci.notna().to_numpy()
        vals = sc[ci.to_numpy()[ok].astype(np.int64)]
        chart_cov[name] = int(np.isfinite(vals).sum())

    methods = {}
    rows = []
    for name in score_cols:
        methods[name] = {"coverage": {
            "n_test_charts": int(test_chart_ids.size),
            "n_scored_test_charts": chart_cov[name],
            "n_test_records": int(used_records[name]),
            "n_test_players": int(used_players[name]),
            "n_test_comparisons": int(pairs_total),
        }}
        for conv in CONVENTIONS:
            a = acc[name][conv]
            if conv == "macro":
                nll = a["macro"] / a["n"] if a["n"] else float("nan")
                denom = a["n"]
            else:
                nll = a["sum"] / a["den"] if a["den"] else float("nan")
                denom = a["den"]
            rec = {
                "nll": float(nll),
                "beta": float(betas[name][conv]),
                "beta_at_bound": bool(bound[name][conv]),
                "spearman_lw": float(sp[name]["num"] / sp[name]["w"]) if sp[name]["w"] else float("nan"),
                "spearman_macro": float(sp[name]["mac"] / sp[name]["n"]) if sp[name]["n"] else float("nan"),
                "spearman_fisher_l3": float(np.tanh(sp[name]["fz"] / sp[name]["ls"])) if sp[name]["ls"] else float("nan"),
                "n_players_spearman": int(sp[name]["n"]),
            }
            if args.beta1_diagnostic:
                a1 = acc_b1[name][conv]
                rec["nll_beta1"] = float(
                    (a1["macro"] / a1["n"]) if conv == "macro" and a1["n"]
                    else (a1["sum"] / a1["den"] if a1["den"] else float("nan")))
            methods[name][conv] = rec
            rows.append({"method": name, "convention": conv, **rec,
                         "n_comparisons": int(a["npairs"]),
                         "n_test_charts": chart_cov[name],
                         "n_test_records": int(used_records[name]),
                         "n_test_players": int(used_players[name])})

    out = {
        "meta": {
            "split_table": str(args.split_table),
            "scores": str(args.scores),
            "calib_split": args.calib_split,
            "test_split": args.test_split,
            "min_l": args.min_l,
            "calib_pairs": int(yy.size),
            "calib_players": int(n_players_cal),
            "test_rows": int(len(test)),
            "test_ties": int(ties),
            "test_pairs_all": int(pairs_total),
            "log2": LOG2,
            "common_charts": bool(args.common),
            "seed": args.seed,
            "note": ("beta is fitted on the calibration split under each convention "
                     "and frozen for the test split; no test-set rescaling"),
        },
        "methods": methods,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"[suite] wrote {args.out}", flush=True)
    for name in score_cols:
        print(f"  {name:24s} pair={methods[name]['pair']['nll']:.5f} "
              f"record={methods[name]['record']['nll']:.5f} "
              f"macro={methods[name]['macro']['nll']:.5f} "
              f"lw_rho={methods[name]['pair']['spearman_lw']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
