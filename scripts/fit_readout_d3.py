#!/usr/bin/env python3
"""D3 / BL / BD3: nonlinear global readout and its combination with B.

  D3   s = w_A.z + h(z_g)                     (MLP global residual, linear replaced)
  BL   s = w_A.z + f(z) + w_g.z_g             (B + linear global, joint training)
  BD3  s = w_A.z + f(z) + h(z_g)              (B + MLP global, joint training)

All branches are 512->128->GELU->1 with zero-initialised output; the linear
global branch starts at 0.  Training uses the same record-weighted BT pairs as
arm A/B, AdamW lr=1e-3 wd=1e-4, batch 8192, val-record early stopping.

Controls reuse the same recipe: the global vector replaces by zmean (another
chart view), a per-split permutation, or a random Gaussian.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from fit_core_readout import fit_beta, metrics, pair_arrays  # noqa: E402


def log(m):
    print(f"[d3] {m}", flush=True)


class MLP(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.l1 = nn.Linear(d, hidden)
        self.l2 = nn.Linear(hidden, 1)
        nn.init.zeros_(self.l2.weight)
        nn.init.zeros_(self.l2.bias)

    def forward(self, x):
        return self.l2(F.gelu(self.l1(x))).squeeze(-1)


class Arm(nn.Module):
    def __init__(self, dim, hidden, mean_mlp, g_mlp, g_lin):
        super().__init__()
        self.f = MLP(dim, hidden) if mean_mlp else None
        self.h = MLP(dim, hidden) if g_mlp else None
        self.wg = nn.Parameter(torch.zeros(dim)) if g_lin else None

    def forward(self, z, g):
        out = 0.0
        if self.f is not None:
            out = out + self.f(z)
        if self.h is not None:
            out = out + self.h(g)
        if self.wg is not None:
            out = out + g @ self.wg
        return out


def train(arm, tr, va, base_tr, base_va, args, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Ztr = torch.as_tensor(tr["z"], dtype=torch.float32)
    Gtr = torch.as_tensor(tr["g"], dtype=torch.float32)
    Zva = torch.as_tensor(va["z"], dtype=torch.float32)
    Gva = torch.as_tensor(va["g"], dtype=torch.float32)
    btr = torch.as_tensor(base_tr, dtype=torch.float32)
    bva = torch.as_tensor(base_va, dtype=torch.float32)
    ia = torch.as_tensor(tr["ia"], dtype=torch.long)
    ib = torch.as_tensor(tr["ib"], dtype=torch.long)
    y = torch.as_tensor(tr["y"], dtype=torch.float32)
    w = torch.as_tensor(tr["w"], dtype=torch.float32)
    opt = torch.optim.AdamW(arm.parameters(), lr=args.lr, weight_decay=args.wd)
    n = len(tr["y"])
    spe = max(1, n // args.batch_pairs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, spe * args.epochs),
                                                       eta_min=args.lr * 0.05)
    rng = np.random.default_rng(seed)

    def val_scores():
        with torch.no_grad():
            return (bva + arm(Zva, Gva)).numpy().astype(np.float64)

    best = {"rec": float("inf"), "ep": -1, "state": None}
    bad = 0
    for ep in range(args.epochs):
        perm = rng.permutation(n)
        for s in range(spe):
            idx = perm[s * args.batch_pairs:(s + 1) * args.batch_pairs]
            it = torch.as_tensor(idx, dtype=torch.long)
            logit = (btr[ib[it]] + arm(Ztr[ib[it]], Gtr[ib[it]])
                     - btr[ia[it]] - arm(Ztr[ia[it]], Gtr[ia[it]]))
            loss = (w[it] * F.binary_cross_entropy_with_logits(logit, y[it], reduction="none")).sum() / w[it].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(arm.parameters(), 1.0)
            opt.step()
            sched.step()
        xv = val_scores()
        beta, _ = fit_beta(xv, va["ia"], va["ib"], va["y"], va["w"])
        mv = metrics(xv, va["ia"], va["ib"], va["y"], va["w"], va["pp"], beta)
        if mv["record"] < best["rec"] - 1e-6:
            best = {"rec": mv["record"], "ep": ep, "state": {k: v.detach().clone() for k, v in arm.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    arm.load_state_dict(best["state"])
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--arms-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default="D3,BL,BD3,D3z,BD3z,D3shuf,D3rand")
    ap.add_argument("--max-pairs", type=int, default=2_000_000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-pairs", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    t0 = time.time()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    want = [a.strip() for a in args.arms.split(",") if a.strip()]

    w_a = np.load(args.arms_dir / "A" / "w.npy").astype(np.float64)
    df = pd.read_parquet(args.split_table)
    D = {}
    for split in ("train", "val", "test"):
        z = np.load(args.emb_dir / f"emb_{split}.npz")
        ids = z["ids"].astype(np.int64)
        cmap = {int(b): i for i, b in enumerate(ids)}
        sub = df[df.split == split]
        sub = sub[sub.beatmap_id.astype(int).isin(cmap)].reset_index(drop=True)
        ia, ib, y0, w0, pp = pair_arrays(sub, cmap, args.max_pairs if split == "train" else 0, 0)
        D[split] = dict(ids=ids, cmap=cmap, ia=ia, ib=ib, y=y0, w=w0, pp=pp)

        def wh(a):
            return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
        D[split]["Z"] = wh(z["z"].astype(np.float64))
        D[split]["G"] = wh(z["zg"].astype(np.float64))
        D[split]["M"] = wh(z["zmean"].astype(np.float64))
        log(f"{split}: charts={len(ids)} pairs={len(y0)}")

    used = np.asarray([D["train"]["cmap"][int(b)] for b in df[df.split == "train"].beatmap_id.astype(int).unique()
                       if int(b) in D["train"]["cmap"]])
    for key in ("Z", "G", "M"):
        mu, sd = D["train"][key][used].mean(0), D["train"][key][used].std(0)
        sd = np.where(sd > 1e-9, sd, 1.0)
        for s in D:
            D[s][key] = (D[s][key] - mu) / sd
    base = {s: D[s]["Z"] @ w_a for s in D}
    rng = np.random.default_rng(0)
    Gshuf = {s: D[s]["G"][rng.permutation(len(D[s]["G"]))] for s in D}
    Grand = {s: rng.normal(size=D[s]["G"].shape) for s in D}

    cfg = {
        "D3": dict(mean_mlp=False, g_mlp=True, g_lin=False, gkey="G"),
        "BL": dict(mean_mlp=True, g_mlp=False, g_lin=True, gkey="G"),
        "BD3": dict(mean_mlp=True, g_mlp=True, g_lin=False, gkey="G"),
        "D3z": dict(mean_mlp=False, g_mlp=True, g_lin=False, gkey="M"),
        "BD3z": dict(mean_mlp=True, g_mlp=True, g_lin=False, gkey="M"),
        "D3shuf": dict(mean_mlp=False, g_mlp=True, g_lin=False, gkey="S"),
        "D3rand": dict(mean_mlp=False, g_mlp=True, g_lin=False, gkey="R"),
    }
    def feature(split, key):
        if key == "S":
            return Gshuf[split]
        if key == "R":
            return Grand[split]
        return D[split][key]

    results = {}
    for name in want:
        c = cfg[name]
        nseed = len(seeds) if name not in ("D3shuf", "D3rand") else 1
        per = []
        for seed in seeds[:nseed]:
            tr = dict(z=D["train"]["Z"], g=feature("train", c["gkey"]),
                      ia=D["train"]["ia"], ib=D["train"]["ib"], y=D["train"]["y"], w=D["train"]["w"])
            va = dict(z=D["val"]["Z"], g=feature("val", c["gkey"]), ia=D["val"]["ia"], ib=D["val"]["ib"],
                      y=D["val"]["y"], w=D["val"]["w"], pp=D["val"]["pp"])
            arm = Arm(512, args.hidden, c["mean_mlp"], c["g_mlp"], c["g_lin"])
            best = train(arm, tr, va, base["train"], base["val"], args, seed)
            scores = {}
            for split in ("train", "val", "test"):
                with torch.no_grad():
                    x = base[split] + arm(torch.as_tensor(D[split]["Z"], dtype=torch.float32),
                                          torch.as_tensor(feature(split, c["gkey"]), dtype=torch.float32)).numpy().astype(np.float64)
                scores[split] = x
            xv, xt = scores["val"], scores["test"]
            beta, _ = fit_beta(xv, D["val"]["ia"], D["val"]["ib"], D["val"]["y"], D["val"]["w"])
            mt = metrics(xt, D["test"]["ia"], D["test"]["ib"], D["test"]["y"], D["test"]["w"], D["test"]["pp"], beta)
            log(f"{name} seed={seed} best_ep={best['ep'] + 1} val={best['rec']:.6f} test={mt['record']:.6f} beta={beta:.4f}")
            d = out / name / f"s{str(seed).zfill(2)}"
            d.mkdir(parents=True, exist_ok=True)
            for split in ("val", "test"):
                pd.DataFrame({"beatmap_id": D[split]["ids"], "x": scores[split]}).to_parquet(
                    d / f"scores_{split}.parquet", index=False)
            per.append((scores, {"seed": seed, "best_ep": best["ep"] + 1, "val": best["rec"],
                                 "test": mt, "beta": beta}))
        ens = {split: np.mean([p[0][split] for p in per], axis=0) for split in ("val", "test")}
        beta, _ = fit_beta(ens["val"], D["val"]["ia"], D["val"]["ib"], D["val"]["y"], D["val"]["w"])
        mt = metrics(ens["test"], D["test"]["ia"], D["test"]["ib"], D["test"]["y"], D["test"]["w"],
                     D["test"]["pp"], beta)
        d = out / name / "ensemble"
        d.mkdir(parents=True, exist_ok=True)
        for split in ("val", "test"):
            pd.DataFrame({"beatmap_id": D[split]["ids"], "x": ens[split]}).to_parquet(
                d / f"scores_{split}.parquet", index=False)
        results[name] = {"seeds": [p[1] for p in per], "ensemble": {"test": mt, "beta": beta}}
        log(f"{name} ENSEMBLE test={mt['record']:.6f} beta={beta:.4f}")
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    log(f"DONE elapsed={time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
