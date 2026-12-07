#!/usr/bin/env python3
"""Evaluate D_ext5 on the fixed180_a995 cohort with a frozen val->test protocol.

D_ext5 = post-hoc linear stack on [D, msd_overall, sunny_star, log_n, od, log_len],
z-scored over val charts, pairwise Bradley-Terry NLL + L2=1e-3 fitted on val
record-weighted within-player pairs, then applied to test.  beta is fitted on
val under the record convention and frozen for test.

Also reports D alone, ext2/ext4/ext_len_od, per-convention betas, and a paired
account x mapset bootstrap for D_ext5 - D.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

REPO = Path(__file__).resolve().parents[1]
EXTSETS = {
    "ext2": ["msd", "sunny"],
    "ext4": ["msd", "sunny", "log_n", "od"],
    "ext5": ["msd", "sunny", "log_n", "od", "log_len"],
    "ext_len_od": ["msd", "sunny", "log_len", "od"],
    "len_od_only": ["log_n", "log_len", "od"],
    "len_od": ["log_len", "od"],
    "len_od_n": ["log_n", "log_len", "od"],
    "no_msd_sunny": ["log_n", "log_len", "od"],
}
ALL_FEATS = ["D", "msd", "sunny", "log_n", "od", "log_len"]


def chart_table(split_df: pd.DataFrame, split: str, d_path: Path,
                signals: Path, meta: Path) -> pd.DataFrame:
    ids = np.array(sorted(split_df.loc[split_df.split == split, "beatmap_id"].astype(int).unique()))
    sig = pd.read_parquet(signals, columns=["beatmap_id", "msd_overall", "sunny_star",
                                            "od", "n_notes"]).drop_duplicates("beatmap_id")
    sig = sig.set_index("beatmap_id").reindex(ids)
    md = pd.read_csv(meta, usecols=["beatmap_id", "hit_length"]).drop_duplicates("beatmap_id")
    md = md.set_index("beatmap_id").reindex(ids)
    d = pd.read_parquet(d_path).set_index("beatmap_id")["d"].reindex(ids)
    T = pd.DataFrame({"beatmap_id": ids})
    T["D"] = d.to_numpy(np.float64)
    T["msd"] = sig["msd_overall"].to_numpy(np.float64)
    T["sunny"] = sig["sunny_star"].to_numpy(np.float64)
    T["od"] = sig["od"].to_numpy(np.float64)
    T["log_n"] = np.log1p(sig["n_notes"].to_numpy(np.float64))
    T["log_len"] = np.log(md["hit_length"].to_numpy(np.float64))
    ok = np.isfinite(T[ALL_FEATS].to_numpy()).all(1)
    return T[ok].reset_index(drop=True)


def rows_for(split_df: pd.DataFrame, split: str, T: pd.DataFrame) -> pd.DataFrame:
    pos = {int(b): i for i, b in enumerate(T["beatmap_id"].astype(int))}
    q = split_df[split_df.split == split].copy()
    q = q[[int(b) in pos for b in q["beatmap_id"].astype(int)]].reset_index(drop=True)
    q["ci"] = np.array([pos[int(b)] for b in q["beatmap_id"].astype(int)], dtype=np.int64)
    q["loss"] = q["loss"].astype(np.float64)
    return q


def within_player_pairs(q: pd.DataFrame):
    loss = q["loss"].to_numpy(np.float64)
    ci = q["ci"].to_numpy(np.int64)
    IA, IB, Y, W, P = [], [], [], [], []
    for p, g in enumerate(q.groupby("player_id", sort=False).indices.values()):
        g = np.asarray(g)
        n = len(g)
        if n < 2:
            continue
        ii, jj = np.triu_indices(n, 1)
        gi, gj = g[ii], g[jj]
        y = np.where(loss[gi] < loss[gj], 1.0,
                     np.where(loss[gi] > loss[gj], 0.0, 0.5))
        IA.append(ci[gi]); IB.append(ci[gj]); Y.append(y)
        W.append(np.full(len(ii), 2.0 / (n - 1)))
        P.append(np.full(len(ii), p))
    return (np.concatenate(IA), np.concatenate(IB), np.concatenate(Y),
            np.concatenate(W), np.concatenate(P))


def fit_bt(X, ia, ib, y, w, lam=1e-3):
    def f(t):
        u = (X[ib] - X[ia]) @ t
        loss = np.logaddexp(0.0, u) - y * u
        r = expit(u) - y
        g = (X[ib] - X[ia]).T @ (w * r) / w.sum() + 2.0 * lam * t
        return float((w * loss).sum() / w.sum() + lam * t @ t), g
    r = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=2000, gtol=1e-12, ftol=1e-15))
    return r.x, float(r.fun)


def fit_beta(x, ia, ib, y, w):
    dz = (x[ib] - x[ia]).astype(np.float64)

    def nll(b):
        z = b * dz
        return float((w * (np.logaddexp(0.0, z) - y * z)).sum() / w.sum())

    return float(minimize_scalar(nll, bounds=(1e-6, 1e3), method="bounded").x)


def metrics(x, ia, ib, y, w, player, beta):
    z = beta * (x[ib] - x[ia])
    loss = np.logaddexp(0.0, z) - y * z
    cnt = np.bincount(player)
    sm = np.bincount(player, weights=loss)
    nz = cnt > 0
    macro = float(np.mean(sm[nz] / cnt[nz]))
    return {"pair": float(loss.mean()), "record": float((w * loss).sum() / w.sum()),
            "macro": macro, "beta": float(beta), "n": int(len(y))}


def bootstrap_delta(acc, m1, m2, w, diff, reps=600, seed=20261201):
    rng = np.random.default_rng(seed)
    _, ai = np.unique(acc, return_inverse=True)
    _, mi = np.unique(np.r_[m1, m2], return_inverse=True)
    left, right = np.split(mi, 2)
    distinct = left != right
    out = []
    for _ in range(reps):
        aw = rng.poisson(1, size=ai.max() + 1)
        mw = rng.poisson(1, size=mi.max() + 1)
        cnt = aw[ai] * mw[left] * np.where(distinct, mw[right], 1)
        tot = cnt @ w
        if tot:
            out.append(float(cnt @ (w * diff) / tot))
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-table", type=Path,
                    default=REPO / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--d-val", type=Path, required=True)
    ap.add_argument("--d-test", type=Path, required=True)
    ap.add_argument("--signals", type=Path,
                    default=REPO / "data/processed/rank_signals_1k.parquet")
    ap.add_argument("--meta", type=Path,
                    default=REPO / "data/processed/beatmap_meta_full.csv")
    ap.add_argument("--calib-split", choices=["val", "train"], default="val")
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--beta", type=float, default=None,
                    help="fixed beta (skip val beta fitting); e.g. 1.0")
    ap.add_argument("--raw-d", action="store_true",
                    help="do not z-score D; use raw chart scores in the stack")
    ap.add_argument("--fixed-beta", type=float, default=None,
                    help="if set, use this beta for D/ext5 instead of fitting on val")
    ap.add_argument("--bootstrap-reps", type=int, default=600)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    split_df = pd.read_parquet(args.split_table)

    Tv = chart_table(split_df, "val", args.d_val, args.signals, args.meta)
    Tt = chart_table(split_df, "test", args.d_test, args.signals, args.meta)
    qv = rows_for(split_df, "val", Tv)
    qt = rows_for(split_df, "test", Tt)
    print(f"[d-ext5] charts val={len(Tv)} test={len(Tt)} rows val={len(qv)} test={len(qt)}")

    mu = Tv[ALL_FEATS].to_numpy().mean(0)
    sd = Tv[ALL_FEATS].to_numpy().std(0)
    sd[sd == 0] = 1.0
    if args.raw_d:
        mu[0] = 0.0
        sd[0] = 1.0
    Zv = (Tv[ALL_FEATS].to_numpy() - mu) / sd
    Zt = (Tt[ALL_FEATS].to_numpy() - mu) / sd

    ia, ib, y, w, player = within_player_pairs(qv)
    iat, ibt, yt, wt, playert = within_player_pairs(qt)
    print(f"[d-ext5] pairs val={len(y)} test={len(yt)}")

    res = {"cohort": "fixed180_a995", "split_table": str(args.split_table),
           "calib_split": args.calib_split, "lam": args.lam,
           "fixed_beta": args.fixed_beta,
           "coverage": {"val_charts": int(len(Tv)), "test_charts": int(len(Tt)),
                        "val_rows": int(len(qv)), "test_rows": int(len(qt)),
                        "val_pairs": int(len(y)), "test_pairs": int(len(yt))},
           "features": ALL_FEATS, "zscore_mu": mu.tolist(), "zscore_sd": sd.tolist(),
           "fits": {}, "metrics": {}, "bootstrap": {}}

    preds = {}
    for name, feats in [("D", ["D"]), ("ext2", EXTSETS["ext2"]), ("ext4", EXTSETS["ext4"]),
                        ("ext5", EXTSETS["ext5"]), ("ext_len_od", EXTSETS["ext_len_od"]),
                        ("len_od_only", EXTSETS["len_od_only"]),
                        ("len_od", EXTSETS["len_od"]),
                        ("len_od_n", EXTSETS["len_od_n"])]:
        cols = ["D"] + feats if name != "D" else ["D"]
        idx = [ALL_FEATS.index(c) for c in cols]
        Xv, Xt = Zv[:, idx], Zt[:, idx]
        if name == "D":
            wts = np.zeros(len(cols)); wts[0] = 1.0
            wts = np.array([1.0])
            fit_nll = float("nan")
        else:
            wts, fit_nll = fit_bt(Xv, ia, ib, y, w, args.lam)
        xv, xt = Xv @ wts, Xt @ wts
        if args.fixed_beta is None:
            b_rec = args.beta if args.beta is not None else fit_beta(xv, ia, ib, y, w)
        else:
            b_rec = float(args.fixed_beta)
        m = metrics(xt, iat, ibt, yt, wt, playert, b_rec)
        res["fits"][name] = {"features": cols,
                             "beta_weights": [float(v) for v in wts],
                             "fit_nll": None if not np.isfinite(fit_nll) else float(fit_nll)}
        res["metrics"][name] = {"record_beta": m}
        # per-convention beta, table.md protocol
        if args.fixed_beta is None:
            b_pair = args.beta if args.beta is not None else fit_beta(xv, ia, ib, y, np.ones_like(w))
            Np = len(np.unique(player))
            c = np.bincount(player, minlength=Np).astype(float)[player]
            b_macro = args.beta if args.beta is not None else fit_beta(xv, ia, ib, y, 1.0 / (Np * c))
        else:
            b_pair = b_macro = float(args.fixed_beta)
        res["metrics"][name]["pair_beta"] = metrics(xt, iat, ibt, yt, wt, playert, b_pair)
        res["metrics"][name]["macro_beta"] = metrics(xt, iat, ibt, yt, wt, playert, b_macro)
        preds[name] = (xv, xt)
        m0 = m
        print(f"[d-ext5] {name:11s} record={m0['record']:.6f} pair={m0['pair']:.6f} "
              f"macro={m0['macro']:.6f} beta={m0['beta']:.4f} fit_nll={fit_nll}")

    # paired bootstrap: D_ext5 - D under the record convention
    _, xt_d = preds["D"]
    _, xt_e = preds["ext5"]
    b_d = res["metrics"]["D"]["record_beta"]["beta"]
    b_e = res["metrics"]["ext5"]["record_beta"]["beta"]
    zd = b_d * (xt_d[ibt] - xt_d[iat]); ld = np.logaddexp(0.0, zd) - yt * zd
    ze = b_e * (xt_e[ibt] - xt_e[iat]); le = np.logaddexp(0.0, ze) - yt * ze
    diff = le - ld
    mapset = pd.read_csv(args.meta, usecols=["beatmap_id", "beatmapset_id"])         .drop_duplicates("beatmap_id").set_index("beatmap_id")["beatmapset_id"]
    ms = mapset.reindex(Tt["beatmap_id"].astype(int)).to_numpy()
    acc = qt["player_id_base"].to_numpy()
    point = float(np.average(diff, weights=wt))
    ci = bootstrap_delta(acc[iat], ms[iat], ms[ibt], wt, diff, reps=args.bootstrap_reps)
    res["bootstrap"]["ext5_minus_D_record"] = {
        "delta": point, "ci95": ci, "reps": args.bootstrap_reps,
        "note": "negative = D_ext5 better"}
    print(f"[d-ext5] D_ext5 - D record delta={point:+.6f} CI={ci}")

    # chart-level score table
    rows = []
    for split, T, xx in (("val", Tv, preds["ext5"][0]), ("test", Tt, preds["ext5"][1])):
        d = pd.DataFrame({"beatmap_id": T["beatmap_id"].astype(int), "split": split,
                          "D": T["D"].to_numpy(), "D_ext5": xx})
        for c in ["msd", "sunny", "log_n", "od", "log_len"]:
            d[c] = T[c].to_numpy()
        rows.append(d)
    pd.concat(rows, ignore_index=True).to_parquet(out / "scores_d_ext5.parquet", index=False)
    (out / "d_ext5_fixed180.json").write_text(json.dumps(res, indent=2) + "\n")
    flat = []
    for name, v in res["metrics"].items():
        row = {"method": name}
        for conv in ("record_beta", "pair_beta", "macro_beta"):
            for k in ("pair", "record", "macro", "beta"):
                row[f"{conv}.{k}"] = v[conv][k]
        flat.append(row)
    pd.DataFrame(flat).to_csv(out / "metrics_d_ext5.csv", index=False)
    print("WROTE", out)


if __name__ == "__main__":
    main()
