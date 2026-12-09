#!/usr/bin/env python3
"""Oracle weighting sensitivity for the rate-matched VSRG x DCR overlap.

The default oracle is the unconstrained Bradley-Terry MLE over every within-player
pair, i.e. each *comparison* carries the same weight.  Two other weightings are
natural (and match the repo's rank-protocol conventions):

  pair   : each within-player comparison equal            (default)
  chart  : each chart carries the same total pair weight  (IPF-balanced)
  record : each (player, chart) record equal              (w_p = 2/(l_p-1))
  macro  : each player equal                              (w_p = 2/(l_p(l_p-1)))

All four are refit on the same 39 rate-1.0 charts and then compared with Sunny,
Dan and the raw player records (chart level) and with each player's loss ordering
(record-equal per-player Spearman).

Usage:
  python scripts/analyze_vsrg_oracle_weighting.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr


def build_pairs(df: pd.DataFrame, chart_ids: np.ndarray):
    pos = {int(c): i for i, c in enumerate(chart_ids)}
    I, J, Z, P = [], [], [], []
    grp = df.groupby("seg", sort=False)
    seg_l = grp.size().to_numpy()
    for p, (_, g) in enumerate(grp):
        if len(g) < 2:
            continue
        c = np.fromiter((pos[int(x)] for x in g.beatmap_id), dtype=np.int32)
        lo = g.loss.to_numpy()
        ii, jj = np.triu_indices(len(g), 1)
        z = -np.sign(lo[ii] - lo[jj])
        keep = z != 0
        I.append(c[ii[keep]]); J.append(c[jj[keep]]); Z.append(z[keep])
        P.append(np.full(int(keep.sum()), p, dtype=np.int64))
    return (np.concatenate(I).astype(np.int64), np.concatenate(J).astype(np.int64),
            np.concatenate(Z).astype(np.float64), np.concatenate(P), seg_l)


def fit_bt(n: int, I, J, Z, w=None, lam: float = 1e-4):
    w = np.ones(len(I)) if w is None else np.asarray(w, dtype=np.float64)

    def fg(b):
        delta = b[J] - b[I]
        zd = Z * delta
        loss = float(np.sum(w * np.logaddexp(0.0, -zd)) + lam * np.sum(b * b))
        p = 0.5 * (1.0 - np.tanh(0.5 * zd))
        coef = w * (-Z * p)
        g = np.bincount(J, weights=coef, minlength=n) - np.bincount(I, weights=coef, minlength=n)
        g += 2.0 * lam * b
        return loss, g

    res = minimize(fg, np.zeros(n), jac=True, method="L-BFGS-B",
                   options={"maxiter": 5000, "gtol": 1e-12, "ftol": 1e-14})
    return res.x - res.x.mean()


def chart_balanced_weights(n: int, I, J, iters: int = 200, tol: float = 1e-9):
    w = np.ones(len(I))
    for _ in range(iters):
        T = np.bincount(I, weights=w, minlength=n) + np.bincount(J, weights=w, minlength=n)
        s = T.mean() / np.maximum(T, 1e-12)
        w = w * np.sqrt(s[I] * s[J])
        w /= w.mean()
        if np.max(np.abs(T / T.mean() - 1.0)) < tol:
            break
    return w


def per_player(d: np.ndarray, pb: pd.DataFrame, lab: pd.Index, min_l: int):
    rs, ls = [], []
    for _, g in pb.groupby("seg", sort=False):
        if len(g) < min_l:
            continue
        r = spearmanr(d[lab.get_indexer(g.beatmap_id)], g.loss.to_numpy(float)).statistic
        if np.isfinite(r):
            rs.append(r); ls.append(len(g))
    r = np.asarray(rs); l = np.asarray(ls, float)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999)); w = np.maximum(l - 3, 1e-9)
    return {"n_players": int(r.size), "n_records": int(l.sum()),
            "lw": float((r * l).sum() / l.sum()), "macro": float(r.mean()),
            "fisher_l3": float(np.tanh((z * w).sum() / w.sum()))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--charts", default="results/vsrg_overlap_oracle/charts_rate1.csv")
    ap.add_argument("--pairbest", default="data/processed/step1_full_pairbest.parquet")
    ap.add_argument("--out-dir", default="results/vsrg_overlap_oracle")
    ap.add_argument("--min-l", type=int, default=10)
    args = ap.parse_args()

    c = pd.read_csv(args.charts).set_index("beatmap_id")
    ids = c.index.to_numpy(np.int64)
    pb = pd.read_parquet(args.pairbest,
                         columns=["beatmap_id", "player_id_base", "player_seg", "loss"])
    pb = pb[pb.beatmap_id.isin(set(ids.tolist()))].copy()
    pb["seg"] = pb.player_id_base.astype(str) + "_" + pb.player_seg.astype(str)

    I, J, Z, P, seg_l = build_pairs(pb, ids)
    n = len(ids)
    l_p = seg_l.astype(float)
    C_p = l_p * (l_p - 1) / 2.0
    w_macro = 1.0 / C_p[P]
    w_record = l_p[P] / C_p[P]
    w_macro /= w_macro.mean()      # normalize so the L2 term keeps its scale
    w_record /= w_record.mean()
    w_chart = chart_balanced_weights(n, I, J)

    weights = {"pair": None, "chart": w_chart, "record": w_record, "macro": w_macro}
    bs = {k: fit_bt(n, I, J, Z, w=v) for k, v in weights.items()}

    def nll(b, w=None):
        e = np.logaddexp(0.0, -(Z * (b[J] - b[I])))
        return float(e.mean() if w is None else np.sum(w * e) / np.sum(w))

    raw = pb.groupby("beatmap_id")["loss"].mean().reindex(c.index).to_numpy(float)
    resid = (pb.loss - pb.groupby("seg")["loss"].transform("mean")).groupby(
        pb.beatmap_id).mean().reindex(c.index).to_numpy(float)
    deg = np.bincount(I, minlength=n) + np.bincount(J, minlength=n)

    out = {"n_charts": int(n), "n_pairs": int(len(I)),
           "pair_degree": {"min": int(deg.min()), "median": float(np.median(deg)),
                           "max": int(deg.max())},
           "nll": {k: {"unweighted": nll(b), "chart_weighted": nll(b, w_chart)}
                   for k, b in bs.items()},
           "spearman_vs_pair_oracle": {k: float(spearmanr(bs["pair"], b).statistic)
                                       for k, b in bs.items()},
           "chart_level": {}, "per_player": {}}
    for name, v in (("sunny", c.sunny_star.to_numpy(float)),
                    ("dan", c.expected.to_numpy(float)),
                    ("records_raw", raw), ("records_resid", resid),
                    ("msd", c.msd_overall.to_numpy(float))):
        out["chart_level"][name] = {k: float(spearmanr(b, v).statistic) for k, b in bs.items()}
    for k, b in bs.items():
        out["per_player"][k] = per_player(b, pb, c.index, args.min_l)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / "oracle_weighting.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))
    df = pd.DataFrame({"beatmap_id": ids, "sunny_star": c.sunny_star.to_numpy(float),
                       "dan": c.expected.to_numpy(float), "records_raw": raw,
                       "records_resid": resid, "pair_degree": deg})
    for k, b in bs.items():
        df[f"b_{k}"] = b
    df.to_csv(Path(args.out_dir) / "oracle_weighting_charts.csv", index=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
