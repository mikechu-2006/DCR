#!/usr/bin/env python3
"""Readout arms A / B / D1 / D2 on frozen full-chart chart vectors.

All arms share: judgement-weighted chart vector z (from post_v2 npz), train-only
z-score, record-weighted within-player BT pairs (same sampler as the v2 probe),
lambda selected on full val, beta fitted on val and frozen on test.

  A   : BT linear head on z (v2 reproduction, gate 0.5699968)
  B   : A's score + 512->128->1 GELU residual head, last layer zero-init, A frozen
  D1  : A's score + w_g^T z_g ; w_h frozen at A, only w_g fitted (pure residual)
  D2  : joint BT linear head on [z_h, z_g], initialised at (w_A, 0)

The global block z_g is L2-normalised and z-scored with its own train statistics,
mirroring the v2 global readout.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_core_readout import fit_beta, metrics, pair_arrays  # noqa: E402


# ----------------------------------------------------------------------------- io

def log(msg: str):
    print(f"[arms] {msg}", flush=True)


def load_npz(path: Path):
    z = np.load(path)
    ids = z["ids"].astype(np.int64)
    x = z["z"].astype(np.float64)
    zg = z["zg"].astype(np.float64) if "zg" in z.files else None
    return ids, x, zg


def whiten(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def stats_fit(Z: np.ndarray, used: np.ndarray):
    mu = Z[used].mean(axis=0)
    sd = Z[used].std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return mu, sd


# ------------------------------------------------------------------------ fitting

def fit_bt(Z, ia, ib, y, w, lam: float, base=None, init=None, maxiter: int = 200):
    """Weighted BT NLL, optional fixed per-chart base score and warm start."""
    nc, d = Z.shape
    sw = float(w.sum())
    w = w.astype(np.float64)
    y = y.astype(np.float64)
    b = np.zeros(nc, np.float64) if base is None else np.asarray(base, np.float64)
    theta0 = np.zeros(d, np.float64) if init is None else np.asarray(init, np.float64).copy()

    def f(theta):
        s = Z @ theta + b
        u = s[ib] - s[ia]
        loss = np.logaddexp(0.0, u) - y * u
        r = 1.0 / (1.0 + np.exp(-np.clip(u, -60, 60))) - y
        g = (Z.T @ (np.bincount(ib, weights=w * r, minlength=nc)
                    - np.bincount(ia, weights=w * r, minlength=nc))) / sw
        g += 2.0 * lam * theta
        return float((w * loss).sum() / sw + lam * float(theta @ theta)), g

    from scipy.optimize import minimize
    r = minimize(f, theta0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-10, ftol=1e-14))
    return r.x, float(r.fun)


def predict(Z, w, base=None):
    x = Z @ w
    return x if base is None else x + base


def eval_scores(x, pairs):
    ia, ib, y, ww, pp = pairs
    beta, _ = fit_beta(x, ia, ib, y, ww)
    return beta, metrics(x, ia, ib, y, ww, pp, beta)


# ------------------------------------------------------------------------ arm B

def train_residual_mlp2(tr, va, w_a, base_tr, base_va, args, seed: int):
    """Same as above but snapshots best-episode state dict properly."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(args.device)
    d = tr["z"].shape[1]
    head = nn.Sequential(nn.Linear(d, args.hidden), nn.GELU(), nn.Linear(args.hidden, 1)).to(device)
    with torch.no_grad():
        head[-1].weight.zero_()
        head[-1].bias.zero_()
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)

    Ztr = torch.as_tensor(tr["z"], dtype=torch.float32, device=device)
    Zva = torch.as_tensor(va["z"], dtype=torch.float32, device=device)
    btr = torch.as_tensor(base_tr, dtype=torch.float32, device=device)
    bva = torch.as_tensor(base_va, dtype=torch.float32, device=device)
    ia = torch.as_tensor(tr["ia"], dtype=torch.long, device=device)
    ib = torch.as_tensor(tr["ib"], dtype=torch.long, device=device)
    yy = torch.as_tensor(tr["y"], dtype=torch.float32, device=device)
    ww = torch.as_tensor(tr["w"], dtype=torch.float32, device=device)

    n = len(tr["y"])
    steps_per_epoch = max(1, n // args.batch_pairs)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total), eta_min=args.lr * 0.05)
    rng = np.random.default_rng(seed)

    def scores(Zt, bt):
        with torch.no_grad():
            return (bt + head(Zt).squeeze(-1)).cpu().numpy().astype(np.float64)

    best = {"rec": float("inf"), "ep": -1, "state": None}
    bad = 0
    for ep in range(args.epochs):
        perm = rng.permutation(n)
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch_pairs:(s + 1) * args.batch_pairs]
            it = torch.as_tensor(idx, dtype=torch.long)
            logit = (btr[ib[it]] + head(Ztr[ib[it]]).squeeze(-1)
                     - btr[ia[it]] - head(Ztr[ia[it]]).squeeze(-1))
            loss = (ww[it] * F.binary_cross_entropy_with_logits(logit, yy[it], reduction="none")).sum() / ww[it].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
        xv = scores(Zva, bva)
        beta, mv = eval_scores(xv, (va["ia"], va["ib"], va["y"], va["w"], va["pp"]))
        rec = mv["record"]
        log(f"  B seed={seed} ep={ep + 1} train_loss={float(loss):.5f} val_record={rec:.6f} beta={beta:.4f}")
        if rec < best["rec"] - 1e-6:
            best = {"rec": rec, "ep": ep, "state": {k: v.detach().clone() for k, v in head.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    head.load_state_dict(best["state"])
    return head, best


# ------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arms", default="A,B,D1,D2")
    ap.add_argument("--lam-grid", default="1e-4,1e-3")
    ap.add_argument("--max-pairs", type=int, default=2_000_000)
    ap.add_argument("--maxiter", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="0,1,2", help="B residual-head seeds")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-pairs", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--val-ids", type=Path, default=None)
    ap.add_argument("--limit-pairs", type=int, default=0,
                    help="smoke mode: cap train pairs for the MLP arm")
    args = ap.parse_args(argv)
    t0 = time.time()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    lams = [float(x) for x in args.lam_grid.split(",") if x.strip()]

    split_df = pd.read_parquet(args.split_table)
    val_keep = None
    if args.val_ids is not None:
        val_keep = {int(x.strip()) for x in args.val_ids.read_text().splitlines() if x.strip()}

    data = {}
    for split in ("train", "val", "test"):
        ids, z, zg = load_npz(args.emb_dir / f"emb_{split}.npz")
        cmap = {int(b): i for i, b in enumerate(ids)}
        sub = split_df[split_df.split == split].copy()
        sub = sub[sub.beatmap_id.astype(int).isin(cmap)].reset_index(drop=True)
        cap = args.max_pairs if split == "train" else 0
        if split == "train" and args.limit_pairs:
            cap = args.limit_pairs
        ia, ib, y, w, pp = pair_arrays(sub, cmap, cap, args.seed)
        data[split] = dict(ids=ids, z=whiten(z), zg=(whiten(zg) if zg is not None else None),
                           cmap=cmap, sub=sub, ia=ia, ib=ib, y=y, w=w, pp=pp,
                           rows=len(sub), sub_ids=sub.beatmap_id.astype(int).unique())
        log(f"{split}: charts={len(ids)} rows={len(sub)} pairs={len(y)}")

    tr = data["train"]
    used = np.asarray([tr["cmap"][int(b)] for b in tr["sub_ids"]], dtype=np.int64)
    mu, sd = stats_fit(tr["z"], used)
    mu_g, sd_g = (stats_fit(tr["zg"], used) if tr["zg"] is not None else (None, None))
    for split in data:
        data[split]["z"] = (data[split]["z"] - mu) / sd
        if data[split]["zg"] is not None:
            data[split]["zg"] = (data[split]["zg"] - mu_g) / sd_g
    np.savez(out / "feature_stats.npz", mu=mu, sd=sd,
             mu_g=np.zeros_like(mu) if mu_g is None else mu_g,
             sd_g=np.ones_like(mu) if sd_g is None else sd_g)

    # clean-val pair set (beta calibration only)
    clean = None
    if val_keep is not None:
        vsub = split_df[(split_df.split == "val") & split_df.beatmap_id.astype(int).isin(val_keep)].copy()
        vsub = vsub[vsub.beatmap_id.astype(int).isin(data["val"]["cmap"])].reset_index(drop=True)
        cia, cib, cy, cw, cpp = pair_arrays(vsub, data["val"]["cmap"], 0, args.seed)
        clean = (cia, cib, cy, cw, cpp)
        log(f"clean-val: charts={vsub.beatmap_id.nunique()} pairs={len(cy)}")

    def report(x_val, x_test, tag):
        beta, mv = eval_scores(x_val, (data["val"]["ia"], data["val"]["ib"], data["val"]["y"],
                                       data["val"]["w"], data["val"]["pp"]))
        mt = metrics(x_test, data["test"]["ia"], data["test"]["ib"], data["test"]["y"],
                     data["test"]["w"], data["test"]["pp"], beta)
        res = {"val": mv, "test": mt, "beta_val": beta}
        if clean is not None:
            cia, cib, cy, cw, cpp = clean
            beta_c, _ = fit_beta(x_val, cia, cib, cy, cw)
            mt_c = metrics(x_test, data["test"]["ia"], data["test"]["ib"], data["test"]["y"],
                           data["test"]["w"], data["test"]["pp"], beta_c)
            res["beta_clean_val"] = beta_c
            res["test_clean_val"] = mt_c
        log(f"{tag}: test_record={mt['record']:.6f} beta={beta:.4f}" +
            (f" clean={res['test_clean_val']['record']:.6f}" if clean is not None else ""))
        return res

    def dump_scores(arm_dir, xs):
        arm_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val", "test"):
            pd.DataFrame({"beatmap_id": data[split]["ids"].astype(np.int64),
                          "x": xs[split].astype(np.float64)}).to_parquet(
                arm_dir / f"scores_{split}.parquet", index=False)

    # ------------------------------------------------------------------ arm A
    res_all = {}
    tA = time.time()
    best_a = None
    for lam in lams:
        w, fl = fit_bt(tr["z"], tr["ia"], tr["ib"], tr["y"], tr["w"], lam, maxiter=args.maxiter)
        xv = data["val"]["z"] @ w
        beta, mv = eval_scores(xv, (data["val"]["ia"], data["val"]["ib"], data["val"]["y"],
                                   data["val"]["w"], data["val"]["pp"]))
        log(f"A lam={lam:g} val_record={mv['record']:.6f} sec={time.time() - tA:.1f}")
        if best_a is None or mv["record"] < best_a[0]["val"]["record"]:
            best_a = ({"lam": lam, "fit_loss": fl, "val": mv}, w.copy(), beta)
    a_rec, w_a, beta_a = best_a
    A = out / "A"
    A.mkdir(exist_ok=True)
    np.save(A / "w.npy", w_a)
    x = {s: data[s]["z"] @ w_a for s in data}
    ra = report(x["val"], x["test"], "A")
    ra.update({"lam": a_rec["lam"], "fit_loss": a_rec["fit_loss"], "w": "w.npy",
               "n_train_pairs": int(len(tr["y"]))})
    (A / "metrics.json").write_text(json.dumps(ra, indent=2) + "\n")
    dump_scores(A, x)
    res_all["A"] = ra

    # ------------------------------------------------------------------ arm B
    if "B" in arms:
        B = out / "B"
        B.mkdir(exist_ok=True)
        base = {s: data[s]["z"] @ w_a for s in data}
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        ys = []
        for sd in seeds:
            torch_seed = sd
            head, best = train_residual_mlp2(tr, data["val"], w_a, base["train"], base["val"],
                                             args, torch_seed)
            import torch
            with torch.no_grad():
                xs = {s: base[s] + head(torch.as_tensor(data[s]["z"], dtype=torch.float32,
                                                        device=args.device)).squeeze(-1).cpu().numpy().astype(np.float64)
                      for s in data}
            rb = report(xs["val"], xs["test"], f"B seed={sd} best_ep={best['ep'] + 1}")
            rb.update({"seed": sd, "best_ep": best["ep"] + 1, "val_record_best": best["rec"],
                       "hidden": args.hidden, "lr": args.lr, "wd": args.wd,
                       "epochs": args.epochs, "batch_pairs": args.batch_pairs})
            (B / f"metrics_seed{sd}.json").write_text(json.dumps(rb, indent=2) + "\n")
            d = B / f"s{str(sd).zfill(2)}"
            d.mkdir(exist_ok=True)
            torch.save({"state_dict": head.state_dict(), "seed": sd,
                        "hidden": args.hidden, "best_ep": best["ep"] + 1,
                        "feature_stats": str(out / "feature_stats.npz"),
                        "w_a": str(A / "w.npy")}, d / "head.pt")
            dump_scores(d, xs)
            ys.append(xs)
            res_all[f"B_s{sd}"] = rb
        # seed-mean score ensemble
        xs = {s: np.mean([yy[s] for yy in ys], axis=0) for s in data}
        rb = report(xs["val"], xs["test"], "B ensemble")
        rb["seeds"] = seeds
        (B / "metrics_ensemble.json").write_text(json.dumps(rb, indent=2) + "\n")
        dump_scores(B / "ensemble", xs)
        res_all["B_ens"] = rb

    # ------------------------------------------------------------- arms D1/D2
    if "D1" in arms or "D2" in arms:
        if tr["zg"] is None:
            raise SystemExit("no zg in embeddings")
        Ztr = np.concatenate([tr["z"], tr["zg"]], axis=1)
        Z = {s: np.concatenate([data[s]["z"], data[s]["zg"]], axis=1) for s in data}
        base_tr = tr["z"] @ w_a
        base = {s: data[s]["z"] @ w_a for s in data}

    if "D1" in arms:
        D = out / "D1"
        D.mkdir(exist_ok=True)
        best = None
        for lam in lams:
            wg, fl = fit_bt(tr["zg"], tr["ia"], tr["ib"], tr["y"], tr["w"], lam,
                            base=base_tr, init=np.zeros(tr["zg"].shape[1]), maxiter=args.maxiter)
            xv = base["val"] + data["val"]["zg"] @ wg
            beta, mv = eval_scores(xv, (data["val"]["ia"], data["val"]["ib"], data["val"]["y"],
                                       data["val"]["w"], data["val"]["pp"]))
            log(f"D1 lam={lam:g} val_record={mv['record']:.6f} |wg|={np.linalg.norm(wg):.4f}")
            if best is None or mv["record"] < best[0]["val"]["record"]:
                best = ({"lam": lam, "fit_loss": fl, "val": mv}, wg.copy(), beta)
        rec, wg, _ = best
        x = {s: base[s] + data[s]["zg"] @ wg for s in data}
        rd = report(x["val"], x["test"], "D1")
        rd.update({"lam": rec["lam"], "fit_loss": rec["fit_loss"], "w_g_norm": float(np.linalg.norm(wg))})
        (D / "metrics.json").write_text(json.dumps(rd, indent=2) + "\n")
        np.save(D / "w_g.npy", wg)
        dump_scores(D, x)
        res_all["D1"] = rd

    if "D2" in arms:
        D = out / "D2"
        D.mkdir(exist_ok=True)
        init = np.concatenate([w_a, np.zeros(tr["zg"].shape[1])])
        best = None
        for lam in lams:
            w, fl = fit_bt(Ztr, tr["ia"], tr["ib"], tr["y"], tr["w"], lam, init=init, maxiter=args.maxiter)
            xv = Z["val"] @ w
            beta, mv = eval_scores(xv, (data["val"]["ia"], data["val"]["ib"], data["val"]["y"],
                                       data["val"]["w"], data["val"]["pp"]))
            log(f"D2 lam={lam:g} val_record={mv['record']:.6f} |wg|={np.linalg.norm(w[len(w_a):]):.4f}")
            if best is None or mv["record"] < best[0]["val"]["record"]:
                best = ({"lam": lam, "fit_loss": fl, "val": mv}, w.copy(), beta)
        rec, w, _ = best
        x = {s: Z[s] @ w for s in data}
        rd = report(x["val"], x["test"], "D2")
        rd.update({"lam": rec["lam"], "fit_loss": rec["fit_loss"],
                   "w_g_norm": float(np.linalg.norm(w[len(w_a):]))})
        (D / "metrics.json").write_text(json.dumps(rd, indent=2) + "\n")
        np.save(D / "w.npy", w)
        dump_scores(D, x)
        res_all["D2"] = rd

    (out / "summary.json").write_text(json.dumps(res_all, indent=2) + "\n")
    log(f"DONE elapsed={time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())