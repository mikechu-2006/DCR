#!/usr/bin/env python3
"""Refit the readout head (2) and the linear stack (4) on VSRG benchmark folds.

Same 5 chart-group folds as scripts/benchmark_sota_linear_eval.py.  The encoder
is frozen (window cache reused); only the ChartHead and the linear stack are
fitted, always on 4 folds and evaluated on the held-out fold.

R0  frozen head (head_p2.pt) + frozen ext5 + OLS beta      (reference)
R2  head refit per fold (BT on Dan ordering) + OLS beta
R3  head refit + 6-feature linear stack (D, msd, sunny, log_n, od, log_len)
SH  R2 with shuffled Dan labels (control)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from step2_chart_encoder import ChartHead  # noqa: E402


def load_npz(path: Path):
    z = np.load(path)
    return (z["u"].astype(np.float32), z["p"].astype(np.float32),
            z["ptr"].astype(np.int64), z["chart_ids"].astype(np.int64))


def chart_scores(head, U, P, ptr, pos, power=2.0):
    """Differentiable note-weighted Lp aggregation over the given chart positions."""
    out = []
    for c in pos:
        a, b = int(ptr[c]), int(ptr[c + 1])
        if b <= a:
            out.append(torch.zeros((), dtype=torch.float32))
            continue
        x = torch.from_numpy(U[a:b])
        w = torch.from_numpy(P[a:b])
        s = head(x).clamp_min(0.0)
        d = ((w * s.pow(power)).sum() / w.sum().clamp_min(1e-9)).pow(1.0 / power)
        out.append(d)
    return torch.stack(out)


def bt_loss(d, exp):
    """BT loss over all pairs in the batch, sign from Dan ordering."""
    n = len(d)
    if n < 2:
        return torch.zeros((), dtype=torch.float32)
    i, j = torch.triu_indices(n, n, offset=1)
    diff = (exp[i] - exp[j])
    mask = diff != 0
    if mask.sum() == 0:
        return torch.zeros((), dtype=torch.float32)
    sgn = torch.sign(diff[mask])
    z = (d[i][mask] - d[j][mask]) * sgn
    return torch.logaddexp(torch.zeros_like(z), -z).mean()


def fit_head(U, P, ptr, pos, exp, init_state, steps, batch, lr, wd, seed, power=2.0):
    torch.manual_seed(seed)
    head = ChartHead(512, 256, 0.1)
    head.load_state_dict(init_state)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(seed)
    exp_t = torch.from_numpy(exp[list(pos)] if False else exp)
    idx_all = np.asarray(pos)
    for step in range(steps):
        take = rng.choice(len(idx_all), size=min(batch, len(idx_all)), replace=False)
        sub = idx_all[take]
        d = chart_scores(head, U, P, ptr, sub, power)
        loss = bt_loss(d, torch.from_numpy(exp[sub]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    head.eval()
    return head


def score(head, U, P, ptr, pos, power=2.0):
    with torch.no_grad():
        return chart_scores(head, U, P, ptr, pos, power).numpy().astype(np.float64)


def _met(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    rho = spearmanr(y, p).statistic if len(y) > 2 else np.nan
    tau = kendalltau(y, p).statistic if len(y) > 2 else np.nan
    return {"n": int(len(y)), "mae": float(np.mean(np.abs(y - p))),
            "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "bias": float(np.mean(y - p)),
            "r2": float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)),
            "spearman": float(rho) if np.isfinite(rho) else None,
            "kendall": float(tau) if np.isfinite(tau) else None}


def boot(y, pred, groups, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    g = np.asarray(groups).astype(str)
    uniq = np.unique(g)
    idx_by = {k: np.flatnonzero(g == k) for k in uniq}
    mv, rv = [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[k] for k in pick])
        mv.append(float(np.mean(np.abs(y[idx] - pred[idx]))))
        r = spearmanr(y[idx], pred[idx]).statistic
        if np.isfinite(r):
            rv.append(float(r))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (None, None)
    a, b = q(mv); c, d = q(rv)
    return {"mae_ci_lo": a, "mae_ci_hi": b, "spearman_ci_lo": c, "spearman_ci_hi": d}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", default="results/benchmark/d300k_win/win_bench.npz")
    ap.add_argument("--head", default="results/unified/fixed180_a995_s1/d300k_lp/"
                                      "uniform_lr/runs/p2/head_p2.pt")
    ap.add_argument("--manifest", default="data/processed/benchmark_manifest.parquet")
    ap.add_argument("--out-dir", default="results/benchmark/eval_refit_head")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--shuffle-control", action="store_true", default=True)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)

    U, P, ptr, ids = load_npz(Path(args.win))
    man = pd.read_parquet(args.manifest)
    mp = pd.read_parquet(REPO / "data/processed/benchmark_d2v_map.parquet")[["row_id", "d2v_id"]]
    man = man.merge(mp, on="row_id", how="left")
    order = {int(v): k for k, v in enumerate(ids)}
    man = man[man["d2v_id"].isin(order)].copy()
    man["pos"] = man["d2v_id"].map(lambda v: order[int(v)])
    man = man.sort_values("pos").reset_index(drop=True)
    y = man["expected"].astype(float).to_numpy()

    feats = pd.read_parquet("data/processed/benchmark_features.parquet") if Path(
        "data/processed/benchmark_features.parquet").exists() else None
    if feats is None:
        raise SystemExit("missing data/processed/benchmark_features.parquet")

    from benchmark_calibrate_eval import make_folds
    strata, splitter = make_folds(man, n_splits=args.folds, seed=args.seed)
    fold = np.full(len(man), -1, dtype=int)
    X0 = y.reshape(-1, 1)
    for k, (_, te) in enumerate(splitter.split(X0, strata, groups=man["chart_group"])):
        fold[te] = k
    man["fold"] = fold

    ck = torch.load(args.head, map_location="cpu", weights_only=False)
    init_state = ck["head"]
    ck_head = ChartHead(512, 256, 0.1); ck_head.load_state_dict(init_state); ck_head.eval()
    d_frozen = score(ck_head, U, P, ptr, man["pos"].tolist())

    FEATS = ["D", "msd", "sunny", "log_n", "od", "log_len"]
    base = man.merge(pd.read_parquet("data/processed/benchmark_signals.parquet")
                     [["row_id", "sunny_star", "msd_overall"]].rename(
                         columns={"sunny_star": "sunny", "msd_overall": "msd"}),
                     on="row_id", how="left")
    base = base.merge(feats, on="row_id", how="left", suffixes=("", "_f"))
    for c in ("log_n", "od", "log_len"):
        if f"{c}_f" in base.columns:
            base[c] = base[f"{c}_f"].fillna(base[c])
    base["D"] = d_frozen
    print("[data] rows", len(base), "windows", len(U), flush=True)

    rng = np.random.default_rng(args.seed)
    oof = {"R2": np.full(len(base), np.nan), "R3": np.full(len(base), np.nan),
           "SH": np.full(len(base), np.nan)}
    train_maes = {"R2": [], "R3": [], "SH": []}
    for k in range(args.folds):
        tr = np.flatnonzero(base["fold"].to_numpy() != k)
        te = np.flatnonzero(base["fold"].to_numpy() == k)
        exp_shuf = y.copy()
        rng.shuffle(exp_shuf)
        for tag, yv, key in (("R2", y, "R2"), ("R3", y, "R3"), ("SH", exp_shuf, "SH")):
            head = fit_head(U, P, ptr, base["pos"].to_numpy(), yv, init_state,
                            args.steps, args.batch, args.lr, args.wd, args.seed + k)
            d_tr = score(head, U, P, ptr, base["pos"].to_numpy()[tr])
            d_te = score(head, U, P, ptr, base["pos"].to_numpy()[te])
            Xtr = base.iloc[tr].copy(); Xtr["D"] = d_tr
            Xte = base.iloc[te].copy(); Xte["D"] = d_te
            if key == "R2":
                cols = ["D"]
            else:
                cols = FEATS
            Ztr = Xtr[cols].to_numpy(float); Zte = Xte[cols].to_numpy(float)
            mu = Ztr.mean(0); sd = Ztr.std(0); sd[sd == 0] = 1
            A = np.c_[np.ones(len(tr)), (Ztr - mu) / sd]
            coef, *_ = np.linalg.lstsq(A, y[tr], rcond=None)
            pred_tr = A @ coef
            pred_te = np.c_[np.ones(len(te)), (Zte - mu) / sd] @ coef
            oof[key][te] = pred_te
            train_maes[key].append(float(np.mean(np.abs(y[tr] - pred_tr))))
            print(f"[fold {k}] {key} train_mae={train_maes[key][-1]:.4f} "
                  f"eval_mae={np.mean(np.abs(y[te]-pred_te)):.4f}", flush=True)

    rows = []
    for key, label in (("R2", "R2 head-refit + beta"), ("R3", "R3 head-refit + 6-feat stack"),
                       ("SH", "SH shuffled-label control")):
        p = oof[key]; ok = np.isfinite(p)
        m = _met(y[ok], p[ok]); b = boot(y[ok], p[ok], base["chart_group"].to_numpy()[ok],
                                         args.bootstrap, args.seed)
        rows.append({"method": label, "coverage": float(ok.mean()), **m, **b,
                     "train_mae_mean": float(np.mean(train_maes[key]))})
        print(f"[{key}] MAE={m['mae']:.4f} rho={m['spearman']:.4f} "
              f"train_mae={np.mean(train_maes[key]):.4f}", flush=True)
    # R0 reference: frozen head + OOF linear calibration on the same folds
    p0 = np.full(len(base), np.nan)
    for k in range(args.folds):
        tr = np.flatnonzero(base["fold"].to_numpy() != k)
        te = np.flatnonzero(base["fold"].to_numpy() == k)
        A = np.c_[np.ones(len(tr)), d_frozen[tr]]
        coef, *_ = np.linalg.lstsq(A, y[tr], rcond=None)
        p0[te] = coef[0] + coef[1] * d_frozen[te]
    m0 = _met(y, p0)
    rows.append({"method": "R0 frozen head + beta (ref)", "coverage": 1.0, **m0})
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    base[["row_id", "expected", "fold"]].assign(**oof).to_parquet(out / "oof.parquet", index=False)
    print(pd.DataFrame(rows)[["method", "coverage", "mae", "spearman"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
