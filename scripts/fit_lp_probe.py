#!/usr/bin/env python3
"""Fit a per-window linear difficulty head with Lp chart aggregation.

Model:
    u_{m,w} = l2(window embedding)           # precomputed
    s_{m,w} = w^T u_{m,w}
    b       = -min_{m,w in train} s_{m,w}
    d_{m,w} = max(s_{m,w} + b, 0)
    d_m     = (sum_w p_w d_{m,w}^p / sum_w p_w)^{1/p}

The head is fitted on train within-player pairs.  Three objectives are
supported:

    bt     pairwise Bradley-Terry NLL on the sign of loss_B - loss_A
    gauss  Gaussian logloss on y = loss_B - loss_A, with a fixed scale
           beta_train = std(y) / std(d_B - d_A) at initialisation
    huber  robust version of the Gaussian objective

p=1 is fitted as the equivalent convex linear logistic model on the
judgement-weighted mean of u.  p>1 uses Adam with multiple inits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]


def load_split(npz_path: Path):
    z = np.load(npz_path)
    u = torch.from_numpy(z["u"].astype(np.float32))
    p = torch.from_numpy(z["p"].astype(np.float32))
    ptr = z["ptr"].astype(np.int64)
    ids = z["chart_ids"].astype(np.int64)
    nwin = np.diff(ptr)
    win_chart = torch.from_numpy(np.repeat(np.arange(len(ids)), nwin).astype(np.int64))
    return u, p, ptr, ids, win_chart


def rows_for(split_df, split, ids):
    pos = {int(b): i for i, b in enumerate(ids)}
    q = split_df[split_df.split == split].copy()
    q = q[[int(b) in pos for b in q.beatmap_id.astype(int)]].reset_index(drop=True)
    q["ci"] = np.array([pos[int(b)] for b in q.beatmap_id.astype(int)], dtype=np.int64)
    q["loss"] = q.loss.astype(np.float64)
    return q


def pair_arrays(q):
    loss = q.loss.to_numpy(np.float64)
    ci = q.ci.to_numpy(np.int64)
    ia, ib, yy, ww, dy = [], [], [], [], []
    for g in q.groupby("player_id", sort=False).indices.values():
        g = np.asarray(g)
        n = len(g)
        if n < 2:
            continue
        ii, jj = np.triu_indices(n, 1)
        gi, gj = g[ii], g[jj]
        y = np.where(loss[gi] < loss[gj], 1.0,
                     np.where(loss[gi] > loss[gj], 0.0, 0.5))
        ia.append(ci[gi])
        ib.append(ci[gj])
        yy.append(y)
        dy.append(loss[gj] - loss[gi])
        ww.append(np.full(len(ii), 2.0 / (n - 1)))
    return (torch.from_numpy(np.concatenate(ia)),
            torch.from_numpy(np.concatenate(ib)),
            torch.from_numpy(np.concatenate(yy).astype(np.float32)),
            torch.from_numpy(np.concatenate(ww).astype(np.float32)),
            torch.from_numpy(np.concatenate(dy).astype(np.float32)))


def chart_scores(u, p, win_chart, w, b, power, nc):
    s = u @ w + b
    s = torch.clamp(s, min=0.0)
    num = torch.zeros(nc, dtype=torch.float32)
    den = torch.zeros(nc, dtype=torch.float32)
    num.index_add_(0, win_chart, p * s.pow(power))
    den.index_add_(0, win_chart, p)
    cnt = torch.zeros(nc, dtype=torch.float32)
    cnt.index_add_(0, win_chart, torch.ones_like(p))
    return (num / torch.where(den > 0, den, cnt).clamp_min(1e-9)).pow(1.0 / power)


def bt(d, ia, ib, y):
    z = d[ib] - d[ia]
    return (torch.logaddexp(torch.zeros_like(z), z) - y * z).mean()


def gauss(d, ia, ib, dy, sy, beta):
    r = (dy - beta * (d[ib] - d[ia])) / sy
    return (r * r).mean()


def huber(d, ia, ib, dy, sy, beta, delta):
    r = (dy - beta * (d[ib] - d[ia])) / sy
    a = r.abs()
    loss = torch.where(a <= delta, 0.5 * r * r, delta * (a - 0.5 * delta))
    return loss.mean()


def fit_p1(u, p, win_chart, nc, ia, ib, y, lam):
    den = torch.zeros(nc).index_add_(0, win_chart, p)
    ubar = torch.zeros(nc, u.size(1))
    ubar.index_add_(0, win_chart, u * p[:, None])
    ubar = ubar / den.clamp_min(1e-9)[:, None]
    w = torch.zeros(u.size(1), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, history_size=20,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        d = ubar @ w
        loss = bt(d, ia, ib, y) + lam * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--win-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=REPO / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--power", type=float, required=True)
    ap.add_argument("--loss", choices=["bt", "gauss", "huber"], default="bt")
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--huber-delta", type=float, default=1.0)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--maxiter", type=int, default=120)
    ap.add_argument("--init-w", type=Path, default=None,
                    help="optional w.npy or fit.json from a p=1 fit")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(max(1, int(args.threads)))
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    split_df = pd.read_parquet(args.split_table)

    data = {}
    for split in ("train", "val", "test"):
        u, p, ptr, ids, win_chart = load_split(args.win_dir / f"win_{split}.npz")
        q = rows_for(split_df, split, ids)
        ia, ib, y, w, dy = pair_arrays(q)
        if args.max_pairs and len(y) > args.max_pairs:
            idx = np.random.default_rng(args.seed).choice(len(y), args.max_pairs,
                                                          replace=False)
            ia, ib, y, w, dy = ia[idx], ib[idx], y[idx], w[idx], dy[idx]
        data[split] = dict(u=u.to(device), p=p.to(device),
                           win_chart=win_chart.to(device), nc=len(ids), ids=ids,
                           ia=ia.to(device), ib=ib.to(device), y=y.to(device),
                           w=w.to(device), dy=dy.to(device), q=q)
        print(f"[lp] {split}: charts={len(ids)} windows={len(p)} pairs={len(y)}",
              flush=True)

    tr = data["train"]
    if args.init_w is not None:
        pth = Path(args.init_w)
        if pth.suffix == ".json":
            w1 = torch.tensor(json.loads(pth.read_text())["w"], dtype=torch.float32,
                              device=device)
        else:
            w1 = torch.from_numpy(np.load(pth).astype(np.float32)).to(device)
        if w1.numel() != tr["u"].size(1):
            raise SystemExit(f"init w has {w1.numel()} dims, features have {tr['u'].size(1)}")
        print(f"[lp] init w from {pth}", flush=True)
    else:
        w1 = fit_p1(tr["u"], tr["p"], tr["win_chart"], tr["nc"],
                    tr["ia"], tr["ib"], tr["y"], args.lam)
    print(f"[lp] p=1 fit |w|={float(w1.norm()):.3f}", flush=True)

    sy = float(tr["dy"].std())
    with torch.no_grad():
        b0 = -torch.min(tr["u"] @ w1)
        d0 = chart_scores(tr["u"], tr["p"], tr["win_chart"], w1, b0,
                          args.power, tr["nc"])
        dd0 = d0[tr["ib"]] - d0[tr["ia"]]
        beta_train = sy / float(dd0.std()) if float(dd0.std()) > 1e-12 else 1.0
    print(f"[lp] loss={args.loss} p={args.power} sy={sy:.6f} "
          f"beta_train={beta_train:.6f} std_dd0={float(dd0.std()):.6f}", flush=True)

    if abs(args.power - 1.0) < 1e-12 and args.loss == "bt":
        w = w1
        b = -torch.min(tr["u"] @ w)
        fit_loss = float("nan")
        init_name = "p1"
    else:
        best = None
        inits = [("p1", w1)]
        for k in range(2):
            scale = 0.05 / max(1e-9, float(w1.std()))
            inits.append((f"rand{k}", torch.randn_like(w1) * scale))
        for name, init in inits:
            w = init.clone().requires_grad_(True)
            opt = torch.optim.Adam([w], lr=2e-3)
            best_local = None
            for it in range(args.maxiter):
                opt.zero_grad()
                b = -torch.min(tr["u"] @ w)
                d = chart_scores(tr["u"], tr["p"], tr["win_chart"], w, b,
                                 args.power, tr["nc"])
                if args.loss == "bt":
                    obj = bt(d, tr["ia"], tr["ib"], tr["y"])
                elif args.loss == "gauss":
                    obj = gauss(d, tr["ia"], tr["ib"], tr["dy"], sy, beta_train)
                else:
                    obj = huber(d, tr["ia"], tr["ib"], tr["dy"], sy,
                                beta_train, args.huber_delta)
                loss = obj + args.lam * (w @ w)
                loss.backward()
                opt.step()
                val = float(loss.detach())
                if best_local is None or val < best_local[0]:
                    best_local = (val, w.detach().clone())
            print(f"[lp] {args.loss} init {name} best_train={best_local[0]:.6f}",
                  flush=True)
            if best is None or best_local[0] < best[0]:
                best = best_local
        w = best[1]
        b = -torch.min(tr["u"] @ w)
        fit_loss = best[0]
        init_name = "p1+random"

    with torch.no_grad():
        bval = float(b.detach())
        for split in ("train", "val", "test"):
            d = data[split]
            dd = chart_scores(d["u"], d["p"], d["win_chart"], w, b,
                              args.power, d["nc"])
            pd.DataFrame({"beatmap_id": d["ids"].astype(np.int64),
                          "d": dd.cpu().numpy().astype(np.float64)}).to_parquet(
                out / f"d_{split}.parquet", index=False)
    np.save(out / "w.npy", w.detach().cpu().numpy())
    res = {"power": args.power, "lam": args.lam, "loss": args.loss,
           "huber_delta": args.huber_delta, "fit_loss": fit_loss,
           "b": bval, "w": w.detach().cpu().numpy().tolist(),
           "n_train_charts": int(tr["nc"]),
           "n_train_pairs": int(len(tr["y"])),
           "maxiter": args.maxiter, "init": init_name,
           "sy": sy, "beta_train": beta_train}
    (out / "fit.json").write_text(json.dumps(res, indent=2) + "\n")
    print("[lp] WROTE", out, flush=True)


if __name__ == "__main__":
    main()
