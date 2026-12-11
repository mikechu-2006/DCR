#!/usr/bin/env python3
"""Refit a per-window ChartHead with Lp chart aggregation (frozen encoder).

For each p:
  d_{m,w} = max(0, ChartHead(l2(h_w)))
  d_m(p) = (sum_w p_w d_{m,w}^p / sum_w p_w)^(1/p)
Fit ChartHead on train within-player BT pairs; select p/checkpoint on val.
All powers use the requested learning rate and the same score scale by default.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy.optimize import minimize_scalar

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data2vec_main"))
sys.path.insert(0, str(REPO / "scripts"))
from step2_chart_encoder import ChartHead  # noqa: E402


def load_win(path):
    z = np.load(path)
    u = torch.from_numpy(z["u"].astype(np.float32))
    p = torch.from_numpy(z["p"].astype(np.float32))
    ptr = z["ptr"].astype(np.int64)
    ids = z["chart_ids"].astype(np.int64)
    win_chart = torch.from_numpy(np.repeat(np.arange(len(ids)), np.diff(ptr)))
    return u, p, win_chart, ids


def pair_arrays(q):
    loss = q["loss"].to_numpy(np.float64)
    ci = q["ci"].to_numpy(np.int64)
    ia, ib, yy, dy, ww, pn = [], [], [], [], [], []
    for g in q.groupby("player_id", sort=False).indices.values():
        g = np.asarray(g)
        n = len(g)
        if n < 2:
            continue
        ii, jj = np.triu_indices(n, 1)
        gi, gj = g[ii], g[jj]
        ia.append(ci[gi]); ib.append(ci[gj])
        yy.append(np.where(loss[gi] < loss[gj], 1.0,
                          np.where(loss[gi] > loss[gj], 0.0, 0.5)))
        dy.append(loss[gj] - loss[gi])
        ww.append(np.full(len(ii), 2.0 / (n - 1)))
        pn.append(np.full(len(ii), float(n)))
    return (torch.from_numpy(np.concatenate(ia)),
            torch.from_numpy(np.concatenate(ib)),
            torch.from_numpy(np.concatenate(yy).astype(np.float32)),
            torch.from_numpy(np.concatenate(dy).astype(np.float32)),
            torch.from_numpy(np.concatenate(ww).astype(np.float32)),
            torch.from_numpy(np.concatenate(pn).astype(np.float32)))


def chart_scores(head, u, p, win_chart, power, nc, scale: float | None = None):
    s = head(u).clamp_min(0.0)
    normalizer = None
    if power > 1.0 and scale is not None:
        s = (s / max(scale, 1e-6)).clamp_max(10.0)
    elif power > 1.0:
        # Scaling by each chart's maximum keeps the powered terms in [0, 1].
        # Multiplying it back after the root preserves scores and gradients.
        s = torch.where(p > 0, s, 0.0)
        normalizer = s.new_zeros(nc).scatter_reduce_(
            0, win_chart, s.detach(), reduce="amax",
        ).clamp_min_(1e-6)
        s = s / normalizer[win_chart]
    num = torch.zeros(nc).index_add_(0, win_chart, p * s.pow(power))
    den = torch.zeros(nc).index_add_(0, win_chart, p)
    cnt = torch.zeros(nc).index_add_(0, win_chart, torch.ones_like(p))
    den = torch.where(den > 0, den, cnt)
    base = num / den.clamp_min(1e-9)
    if normalizer is None:
        return base.clamp_min(1e-6).pow(1.0 / power)
    # The fractional power has an infinite derivative at zero.
    positive = base > 0
    root = torch.where(positive, base, 1.0).pow(1.0 / power)
    return torch.where(positive, normalizer * root, 0.0).clamp_min(1e-6)


def fit_beta(x, ia, ib, y, weights=None):
    dz = (x[ib] - x[ia]).numpy().astype(np.float64)
    yy = y.numpy().astype(np.float64)

    def nll(b):
        z = b * dz
        return float(np.average(np.logaddexp(0.0, z) - yy * z, weights=weights))

    return float(minimize_scalar(nll, bounds=(1e-6, 1e3), method="bounded").x)


def metrics(x, ia, ib, y, ww, beta: float = 1.0):
    diff = x[ib] - x[ia]
    z = beta * diff
    loss = torch.logaddexp(torch.zeros_like(z), z) - y * z
    rec = float((ww * loss).sum() / ww.sum())
    pred = (diff > 0).float()
    pred = torch.where(diff < 0, torch.zeros_like(pred), pred)
    return {"record": rec, "pair": float(loss.mean()),
            "sign_acc": float((pred == y).float().mean()),
            "beta": float(beta), "n": int(len(y))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--win-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=REPO / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--powers", default="1,2,4")
    ap.add_argument("--loss", choices=["bt", "gauss"], default="bt")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--legacy-power-training", action="store_true",
                    help="use the old p>1 learning-rate multiplier and score transform")
    ap.add_argument("--calibrate-val", action="store_true",
                    help="select by val record NLL with beta fitted on val")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--patience", type=int, default=80)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0,
                    help="torch RNG seed (ChartHead init in random mode, dropout)")
    ap.add_argument("--feature-dim", type=int, default=0,
                    help="override ChartHead input dim (0 = cfg model dim; use 1024 "
                         "for the fused 16 s + 60 s bin features)")
    ap.add_argument("--pair-weighting", choices=["pair", "record", "macro"], default="pair",
                    help="BT loss weighting over within-player pairs: pair (default, "
                         "unweighted), record (each player contributes one record, "
                         "w=2/(n-1)), macro (w=1/C(n,2), player-macro)")
    ap.add_argument("--pair-weight-gamma", type=float, default=None,
                    help="continuous family w = (n-1)^gamma per pair: 0 = pair, "
                         "-1 = record; overrides --pair-weighting when set")
    ap.add_argument("--init", choices=["ckpt", "random"], default="ckpt",
                    help="initialise ChartHead from the checkpoint head (default) or fresh")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    powers = [float(x) for x in args.powers.split(",") if x.strip()]
    if not powers or any(not np.isfinite(p) or p <= 0 for p in powers):
        ap.error("--powers requires finite positive power values")
    torch.set_num_threads(max(1, args.threads))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ck_args = ck.get("args") or {}
    dim = int(args.feature_dim) if args.feature_dim else int(ck["cfg"]["model"]["dim"])
    init_state = ck["head"] if args.init == "ckpt" else None
    del ck

    sp = pd.read_parquet(args.split_table)
    data = {}
    for split in ("train", "val", "test"):
        u, p, win_chart, ids = load_win(args.win_dir / f"win_{split}.npz")
        q = sp[sp.split == split].copy()
        q["loss"] = q.loss.astype(np.float64)
        pos = {int(c): i for i, c in enumerate(ids)}
        q = q[q.beatmap_id.isin(pos)].copy()
        q["ci"] = np.array([pos[int(x)] for x in q.beatmap_id], dtype=np.int64)
        ia, ib, y, dy, ww, pn = pair_arrays(q)
        data[split] = dict(u=u, p=p, win_chart=win_chart, ids=ids, nc=len(ids),
                           ia=ia, ib=ib, y=y, dy=dy, ww=ww, pn=pn)
        print(f"[fit] {split} charts={len(ids)} windows={len(u)} pairs={len(y)}",
              flush=True)

    tr = data["train"]
    rows = []
    for power in powers:
        torch.manual_seed(args.seed)
        head = ChartHead(dim, int(ck_args.get("hid", 256)),
                         float(ck_args.get("dropout", 0.1)))
        if args.init == "ckpt":
            head.load_state_dict(init_state, strict=True)
        scale0 = None
        lr = args.lr
        if power > 1.0 and args.legacy_power_training:
            lr *= 0.1
            with torch.no_grad():
                s0 = head(tr["u"]).clamp_min(0.0)
                scale0 = float(s0.mean().clamp_min(1e-6))
        opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=args.wd)
        print(f"[fit] p={power:g} lr={lr:g} legacy_scale={scale0}", flush=True)
        best = None; best_state = None; best_step = None; bad = 0
        history = []
        for step in range(1, args.steps + 1):
            head.train()
            opt.zero_grad()
            d = chart_scores(head, tr["u"], tr["p"], tr["win_chart"], power, tr["nc"], scale0)
            z = d[tr["ib"]] - d[tr["ia"]]
            if args.loss == "bt":
                if args.pair_weight_gamma is not None:
                    wloss = (tr["pn"] - 1.0).pow(float(args.pair_weight_gamma))
                    bce = F.binary_cross_entropy_with_logits(z, tr["y"], reduction="none")
                    loss = (wloss * bce).sum() / wloss.sum().clamp_min(1e-12)
                elif args.pair_weighting == "pair":
                    loss = F.binary_cross_entropy_with_logits(z, tr["y"])
                else:
                    if args.pair_weighting == "record":
                        wloss = 2.0 / (tr["pn"] - 1.0)
                    else:
                        wloss = 1.0 / (tr["pn"] * (tr["pn"] - 1.0) / 2.0)
                    bce = F.binary_cross_entropy_with_logits(z, tr["y"], reduction="none")
                    loss = (wloss * bce).sum() / wloss.sum().clamp_min(1e-12)
            else:
                r = tr["dy"] - args.beta * z
                loss = (r * r).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if step % args.eval_every == 0 or step == args.steps:
                head.eval()
                with torch.no_grad():
                    val = data["val"]
                    dv = chart_scores(head, val["u"], val["p"], val["win_chart"],
                                      power, val["nc"], scale0)
                    beta = args.beta
                    if args.calibrate_val:
                        beta = fit_beta(dv, val["ia"], val["ib"], val["y"], val["ww"])
                    mv = metrics(dv, val["ia"], val["ib"], val["y"], val["ww"], beta)
                history.append({"step": step, "train_loss": float(loss.detach()), **mv})
                if best is None or mv["record"] < best["record"]:
                    best = mv
                    best_step = step
                    best_state = {k: v.clone() for k, v in head.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                print(f"[fit] p={power:g} step={step} train={float(loss.detach()):.4f} "
                      f"val={mv['record']:.6f} sign={mv['sign_acc']:.6f} beta={beta:g}",
                      flush=True)
                if bad * args.eval_every >= args.patience:
                    break
        head.load_state_dict(best_state)
        head.eval()
        with torch.no_grad():
            for split in ("train", "val", "test"):
                d = chart_scores(head, data[split]["u"], data[split]["p"],
                                 data[split]["win_chart"], power, data[split]["nc"], scale0)
                pd.DataFrame({"beatmap_id": data[split]["ids"],
                              "d": d.numpy()}).to_parquet(
                    args.out_dir / f"d_{split}_p{power:g}.parquet", index=False)
            dt = chart_scores(head, data["test"]["u"], data["test"]["p"],
                              data["test"]["win_chart"], power, data["test"]["nc"], scale0)
            mt = metrics(dt, data["test"]["ia"], data["test"]["ib"],
                         data["test"]["y"], data["test"]["ww"], best["beta"])
        torch.save({"head": head.state_dict(), "power": power, "legacy_scale": scale0},
                   args.out_dir / f"head_p{power:g}.pt")
        rows.append({"power": power, "lr": lr, "seed": args.seed,
                     "init": args.init, "pair_weighting": args.pair_weighting,
                     "train_pairs": len(tr["y"]),
                     "best_step": best_step, "best_val": best, "test": mt,
                     "history": history})
        print(f"[fit] DONE p={power:g} best_val={best['record']:.6f} "
              f"test={mt['record']:.6f}", flush=True)
    (args.out_dir / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
