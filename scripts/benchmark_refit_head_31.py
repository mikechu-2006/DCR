#!/usr/bin/env python3
"""3-train / 1-val / 1-test readout refit on VSRG benchmark (chart-group folds).

Each rotation r: test = fold r, val = fold r+1, train = the other 3.
The encoder stays frozen (window cache); only the ChartHead (2) is trained and
only the linear stack (4) is fitted, with early stopping on val.

Variants per rotation (same trained head):
  R2  D + linear beta
  R3  6-feature stack (D, msd, sunny, log_n, od, log_len)
  SH  same training with shuffled labels (control)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from step2_chart_encoder import ChartHead  # noqa: E402
from benchmark_refit_readout import bt_loss, chart_scores, load_npz, _met, boot  # noqa: E402

FEATS = ["D", "msd", "sunny", "log_n", "od", "log_len"]


def score(head, U, P, ptr, pos):
    with torch.no_grad():
        d = chart_scores(head, U, P, ptr, pos).numpy().astype(np.float64)
    return np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)


def fit_linear(Xtr, ytr):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd == 0] = 1
    A = np.c_[np.ones(len(ytr)), (Xtr - mu) / sd]
    coef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return coef, mu, sd


def apply_linear(coef, mu, sd, X):
    return np.c_[np.ones(len(X)), (X - mu) / sd] @ coef


def train_head(U, P, ptr, pos_tr, y_tr, pos_va, y_va, init_state, args):
    torch.manual_seed(args.seed)
    head = ChartHead(512, 256, 0.1)
    head.load_state_dict(init_state)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    rng = np.random.default_rng(args.seed)
    best = float("inf"); best_state = {k: v.clone() for k, v in head.state_dict().items()}
    bad = 0
    for step in range(1, args.max_steps + 1):
        take = rng.choice(len(pos_tr), size=min(args.batch, len(pos_tr)), replace=False)
        sub = pos_tr[take]
        d = chart_scores(head, U, P, ptr, sub)
        loss = bt_loss(d, torch.from_numpy(y_tr[sub]))
        if not torch.isfinite(loss):
            opt.zero_grad()
            continue
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.max_steps:
            head.eval()
            d_va = score(head, U, P, ptr, pos_va)
            coef, mu, sd = fit_linear(d_va.reshape(-1, 1), y_va)
            mae_va = float(np.mean(np.abs(y_va - apply_linear(coef, mu, sd, d_va.reshape(-1, 1)))))
            head.train()
            if mae_va < best - 1e-5:
                best = mae_va; best_state = {k: v.clone() for k, v in head.state_dict().items()}
                bad = 0
            else:
                bad += 1
            if bad >= args.patience:
                break
    head.load_state_dict(best_state); head.eval()
    return head, best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", default="results/benchmark/d300k_win/win_bench.npz")
    ap.add_argument("--head", default="results/unified/fixed180_a995_s1/d300k_lp/"
                                      "uniform_lr/runs/p2/head_p2.pt")
    ap.add_argument("--manifest", default="data/processed/benchmark_manifest.parquet")
    ap.add_argument("--out-dir", default="results/benchmark/eval_refit_head_31")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--bootstrap", type=int, default=1000)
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

    sig = pd.read_parquet("data/processed/benchmark_signals.parquet")[
        ["row_id", "sunny_star", "msd_overall"]].rename(
        columns={"sunny_star": "sunny", "msd_overall": "msd"})
    feat = pd.read_parquet("data/processed/benchmark_features.parquet")
    base = man.merge(sig, on="row_id", how="left").merge(feat, on="row_id", how="left")
    base["D"] = np.nan

    from benchmark_calibrate_eval import make_folds
    strata, splitter = make_folds(man, n_splits=5, seed=args.seed)
    fold = np.full(len(man), -1, dtype=int)
    for k, (_, te) in enumerate(splitter.split(y.reshape(-1, 1), strata,
                                                groups=man["chart_group"])):
        fold[te] = k
    base["fold"] = fold

    ck = torch.load(args.head, map_location="cpu", weights_only=False)
    init_state = ck["head"]
    frozen = ChartHead(512, 256, 0.1); frozen.load_state_dict(init_state); frozen.eval()
    d_frozen = score(frozen, U, P, ptr, base["pos"].tolist())

    rng = np.random.default_rng(args.seed)
    oof = {k: np.full(len(base), np.nan) for k in ("R2", "R3", "SH", "R0")}
    steps = {}
    for r in range(5):
        te_k = r; va_k = (r + 1) % 5
        tr = np.flatnonzero(base["fold"].to_numpy() != te_k)
        tr = tr[base["fold"].to_numpy()[tr] != va_k]
        va = np.flatnonzero(base["fold"].to_numpy() == va_k)
        te = np.flatnonzero(base["fold"].to_numpy() == te_k)
        y_shuf = y.copy(); rng.shuffle(y_shuf)
        for tag, ytrain in (("R2", y), ("SH", y_shuf)):
            head, best_va = train_head(U, P, ptr, base["pos"].to_numpy()[tr], ytrain,
                                       base["pos"].to_numpy()[va], y[va], init_state, args)
            if tag == "R2":
                d_tr = score(head, U, P, ptr, base["pos"].to_numpy()[tr])
                d_va = score(head, U, P, ptr, base["pos"].to_numpy()[va])
                d_te = score(head, U, P, ptr, base["pos"].to_numpy()[te])
                # 4 fitted on val only (test untouched)
                coef, mu, sd = fit_linear(d_va.reshape(-1, 1), y[va])
                oof["R2"][te] = apply_linear(coef, mu, sd, d_te.reshape(-1, 1))
                Xva = base.iloc[va].copy(); Xva["D"] = d_va
                Xte = base.iloc[te].copy(); Xte["D"] = d_te
                coef3, mu3, sd3 = fit_linear(Xva[FEATS].to_numpy(float), y[va])
                oof["R3"][te] = apply_linear(coef3, mu3, sd3, Xte[FEATS].to_numpy(float))
                steps[r] = best_va
            else:
                d_va = score(head, U, P, ptr, base["pos"].to_numpy()[va])
                d_te = score(head, U, P, ptr, base["pos"].to_numpy()[te])
                coef, mu, sd = fit_linear(d_va.reshape(-1, 1), y[va])
                oof["SH"][te] = apply_linear(coef, mu, sd, d_te.reshape(-1, 1))
            print(f"[rot {r}] {tag} val_mae={best_va:.4f} "
                  f"test_mae={np.mean(np.abs(y[te]-oof[tag][te])):.4f}", flush=True)
        coef, mu, sd = fit_linear(d_frozen[va].reshape(-1, 1), y[va])
        oof["R0"][te] = apply_linear(coef, mu, sd, d_frozen[te].reshape(-1, 1))

    rows = []
    for key, label in (("R0", "R0 frozen head + beta"), ("R2", "R2 refit head + beta"),
                       ("R3", "R3 refit head + 6-feat stack"), ("SH", "SH shuffled control")):
        p = oof[key]; ok = np.isfinite(p)
        m = _met(y[ok], p[ok]); b = boot(y[ok], p[ok], base["chart_group"].to_numpy()[ok],
                                         args.bootstrap, args.seed)
        rows.append({"method": label, "coverage": float(ok.mean()), **m, **b})
        print(f"[{key}] MAE={m['mae']:.4f} rho={m['spearman']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    base[["row_id", "expected", "fold"]].assign(**{k: v for k, v in oof.items()}).to_parquet(
        out / "oof.parquet", index=False)
    print(df[["method", "coverage", "mae", "rmse", "r2", "spearman"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
