#!/usr/bin/env python3
"""CM3P readout on fixed180: linear vs residual MLP, with seed variance.

Content = legacy chart_content_cm3p_local.parquet (audio-off), 512-d unit
vectors, z-scored over train charts.  Fit on fixed180 train comparisons only;
select epoch on val record NLL with beta fitted on val; report test.

Models follow scripts/step2_cm3p_rank.py:
  linear : d = w.C
  mlp    : d = w.C + MLP(LayerNorm(C)), last layer zero-init, linear path
           initialised from the linear probe
Optional ext: append [msd_overall, sunny_star] z-scored on train charts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
SPLIT = "data/processed/step1_h4c_fixed180_a995_split.parquet"
CONTENT = "data/processed/chart_content_cm3p_local.parquet"
SIGNALS = "data/processed/rank_signals_1k.parquet"


def build_pairs(rows, pos, cap=None, seed=0):
    rows = rows[rows.beatmap_id.isin(pos)]
    ia, ib, yy, pn = [], [], [], []
    for _, g in rows.groupby("player_id", sort=False):
        ci = np.array([pos[int(b)] for b in g.beatmap_id])
        loss = g.loss.to_numpy(); n = len(ci)
        if n < 2:
            continue
        i, j = np.triu_indices(n, 1)
        ia.append(ci[i]); ib.append(ci[j])
        yy.append(np.where(loss[i] < loss[j], 1.0,
                           np.where(loss[i] > loss[j], 0.0, 0.5)))
        pn.append(np.full(len(i), n))
    ia = np.concatenate(ia).astype(np.int64)
    ib = np.concatenate(ib).astype(np.int64)
    yy = np.concatenate(yy).astype(np.float32)
    pn = np.concatenate(pn).astype(np.float32)
    if cap and len(ia) > cap:
        rng = np.random.default_rng(seed)
        take = np.sort(rng.choice(len(ia), size=cap, replace=False))
        ia, ib, yy, pn = ia[take], ib[take], yy[take], pn[take]
    return ia, ib, yy, pn


def fit_beta(d, ia, ib, y, w):
    dz = (d[ib] - d[ia]).astype(np.float64)

    def nll(b):
        z = b * dz
        return float((w * (np.logaddexp(0.0, z) - y * z)).sum() / w.sum())

    return float(minimize_scalar(nll, bounds=(1e-6, 1e3), method="bounded").x)


def rec_weights(pn):
    return pn / (pn * (pn - 1) / 2.0)


def fit_linear(X, ia, ib, y, lam=1e-3, maxiter=600):
    X = np.asarray(X, np.float64)
    M = X.shape[0]

    def f(w):
        d = X @ w
        z = d[ib] - d[ia]
        loss = np.logaddexp(0.0, z) - y * z
        r = 1.0 / (1.0 + np.exp(-z)) - y
        g = (np.bincount(ib, weights=r, minlength=M) @ X -
             np.bincount(ia, weights=r, minlength=M) @ X) / len(z) + 2 * lam * w
        return float(loss.mean() + lam * w @ w), g

    r = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-9, ftol=1e-13))
    return r.x


class MLP(torch.nn.Module):
    def __init__(self, dim, hid=64, w_lin=None):
        super().__init__()
        self.lin = torch.nn.Linear(dim, 1, bias=False)
        if w_lin is not None:
            with torch.no_grad():
                self.lin.weight.copy_(torch.as_tensor(w_lin, dtype=torch.float32).reshape(1, -1))
        self.norm = torch.nn.LayerNorm(dim)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(dim, hid), torch.nn.GELU(), torch.nn.Linear(hid, 1))
        torch.nn.init.zeros_(self.mlp[-1].weight)
        torch.nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        return (self.lin(x) + self.mlp(self.norm(x))).squeeze(-1)


def fit_mlp(X, ia, ib, y, w_lin, val, seed, steps=120, lr=3e-3,
            wd=1e-4, eval_every=5, patience=30):
    torch.manual_seed(seed)
    model = MLP(X.shape[1], w_lin=w_lin)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.from_numpy(np.asarray(X, np.float32))
    ia_t = torch.from_numpy(ia); ib_t = torch.from_numpy(ib)
    y_t = torch.from_numpy(y)
    best = (float("inf"), None, None)
    bad = 0
    for step in range(1, steps + 1):
        model.train(); opt.zero_grad()
        d = model(Xt)
        z = d[ib_t] - d[ia_t]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                dv = model(Xt).numpy().astype(np.float64)
                wv = rec_weights(val["pn"])
                b = fit_beta(dv, val["ia"], val["ib"], val["y"], wv)
                zz = b * (dv[val["ib"]] - dv[val["ia"]])
                l = np.logaddexp(0.0, zz) - val["y"] * zz
                vn = float((wv * l).sum() / wv.sum())
            if vn < best[0] - 1e-6:
                best = (vn, step, {k: v.clone() for k, v in model.state_dict().items()})
                bad = 0
            else:
                bad += 1
            if bad * eval_every >= patience:
                break
    model.load_state_dict(best[2]); model.eval()
    with torch.no_grad():
        d = model(Xt).numpy().astype(np.float64)
    return d, best[0], best[1]


def test_metrics(dv, ds, val, test):
    wv = rec_weights(val["pn"]); wt = rec_weights(test["pn"])
    b = fit_beta(dv, val["ia"], val["ib"], val["y"], wv)
    z = b * (ds[test["ib"]] - ds[test["ia"]])
    l = np.logaddexp(0.0, z) - test["y"] * z
    nll = float((wt * l).sum() / wt.sum())
    pred = np.where(z > 0, 1.0, np.where(z < 0, 0.0, 0.5))
    acc = float(np.mean(pred == test["y"]))
    return nll, b, acc


def spearman_lw(d, rows, pos, min_l=10):
    num = den = 0.0
    for _, g in rows.groupby("player_id", sort=False):
        idx = np.array([pos[int(b)] for b in g.beatmap_id])
        loss = g.loss.to_numpy()
        ok = np.isfinite(d[idx])
        if ok.sum() < min_l:
            continue
        rho = spearmanr(d[idx][ok], loss[ok]).statistic
        if np.isfinite(rho):
            num += ok.sum() * rho; den += ok.sum()
    return num / den if den else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--cap", type=int, default=2_000_000)
    ap.add_argument("--out", default="results/unified/fixed180_a995_s1/master_table/cm3p_mlp.csv")
    args = ap.parse_args()
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    sp = pd.read_parquet(REPO / SPLIT)
    sp["beatmap_id"] = sp.beatmap_id.astype(np.int64)
    sp["loss"] = sp.loss.astype(np.float64)
    content = pd.read_parquet(REPO / CONTENT).set_index("beatmap_id")
    sig = pd.read_parquet(REPO / SIGNALS).drop_duplicates("beatmap_id").set_index("beatmap_id")

    ids = sorted(set(sp.beatmap_id) & set(content.index))
    pos = {int(b): k for k, b in enumerate(ids)}
    C = np.stack([content.embedding.loc[i] for i in ids]).astype(np.float64)
    C = (C - C.mean(0)) / (C.std(0) + 1e-9)
    ext = np.stack([sig.msd_overall.reindex(ids).to_numpy(),
                    sig.sunny_star.reindex(ids).to_numpy()], 1).astype(np.float64)
    train_ids = set(sp.loc[sp.split == "train", "beatmap_id"].astype(int))
    tr_mask = np.array([int(b) in train_ids for b in ids])
    emu = np.nanmean(ext[tr_mask], 0)
    esd = np.nanstd(ext[tr_mask], 0)
    ext = (ext - emu) / esd
    ext = np.nan_to_num(ext, nan=0.0)
    print(f"[data] charts={len(ids)}", flush=True)

    tr = sp[(sp.split == "train") & sp.beatmap_id.isin(pos)]
    va = sp[(sp.split == "val") & sp.beatmap_id.isin(pos)]
    te = sp[(sp.split == "test") & sp.beatmap_id.isin(pos)]
    ia, ib, yy, pn = build_pairs(tr, pos, cap=args.cap)
    val_ia, val_ib, val_y, val_pn = build_pairs(va, pos)
    test_ia, test_ib, test_y, test_pn = build_pairs(te, pos)
    print(f"[pairs] train={len(ia)} val={len(val_ia)} test={len(test_ia)}", flush=True)

    val = dict(ia=val_ia, ib=val_ib, y=val_y, pn=val_pn,
               rows=va, X=None)
    test = dict(ia=test_ia, ib=test_ib, y=test_y, pn=test_pn, rows=te, X=None)

    rows = []
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    for tag, X in (("cm3p", C), ("cm3p_ext_alg", np.hstack([C, ext]))):
        w_lin = fit_linear(X, ia, ib, yy)
        d = X @ w_lin
        nll, b, acc = test_metrics(d, d, val, test)
        print(f"[{tag} linear] test={nll:.6f} beta={b:.3f} acc={acc:.4f}", flush=True)
        rows.append(dict(model=f"{tag}_linear", seed=-1, test_record=nll, beta=b,
                         sign_acc=acc, spearman_lw=spearman_lw(d, te, pos),
                         best_step=-1))
        for seed in seeds:
            d, vn, step = fit_mlp(X, ia, ib, yy, w_lin, val, seed)
            nll, b, acc = test_metrics(d, d, val, test)
            print(f"[{tag} mlp s{seed}] val={vn:.6f} test={nll:.6f} best_step={step} "
                  f"beta={b:.3f} acc={acc:.4f}", flush=True)
            rows.append(dict(model=f"{tag}_mlp", seed=seed, test_record=nll, beta=b,
                             sign_acc=acc, spearman_lw=spearman_lw(d, te, pos),
                             best_step=step))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df.round(6).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
