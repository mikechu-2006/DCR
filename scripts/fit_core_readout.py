#!/usr/bin/env python
"""Fine-tune / evaluate the core readout arms on the fixed180 P4 cohort.

Arms:
  mean        judgement-weighted h_bar + g_C + convex BT (the strong linear baseline)
  transformer pretrained 512/12 backbone + w^T h_bar + b^T g + v^T z_CLS

The transformer arm uses the two-pass gradient trick: score all unique charts
once without grad, form a_C = dL/dx_C from the pair loss, then re-forward by
chart micro-batch and backprop sum(a_C * x_C).  No activation set of the whole
step is retained.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "data2vec_main"))

from dcr.core_readout import (  # noqa: E402
    CoreCache,
    CoreReadout,
    cores_from_frames,
    load_chart_lengths,
    segment_bounds,
)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--core-cache", default="data/processed/h4c_a20d_core_states")
    ap.add_argument("--chart-lengths", default="data/processed/h4c_a20d_window_notes.parquet")
    ap.add_argument("--split-table", default="data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arm", default="transformer", choices=["mean", "transformer"])
    ap.add_argument("--pretrain", default="")
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff-mult", type=int, default=4)
    ap.add_argument("--train-pairs", type=int, default=2_000_000)
    ap.add_argument("--max-steps", type=int, default=15_000)
    ap.add_argument("--max-steps-smoke", type=int, default=0)
    ap.add_argument("--batch-views", type=int, default=128)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=5_000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--mean-lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--freeze-mean", type=int, default=100)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--micro-tokens", type=int, default=4096)
    ap.add_argument("--micro-attn", type=int, default=4_194_304)
    ap.add_argument("--micro-max-b", type=int, default=16)
    ap.add_argument("--replay-charts", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--limit-train-charts", type=int, default=0)
    ap.add_argument("--limit-val-charts", type=int, default=0)
    return ap.parse_args(argv)


def log(msg: str):
    print(msg, flush=True)


def decode_offsets(n: int, offsets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Map linear pair offsets in a complete graph of n nodes to (i, j), i<j."""
    off = offsets.astype(np.float64)
    d = 2.0 * n - 1.0
    disc = d * d - 8.0 * off
    i = ((d - np.sqrt(np.maximum(disc, 0.0))) / 2.0).astype(np.int64)
    while True:
        before = i * (2 * n - i - 1) // 2
        bad = before > offsets
        if not bad.any():
            break
        i[bad] -= 1
    before = i * (2 * n - i - 1) // 2
    j = i + 1 + offsets - before
    return i, j


def decode_offsets_slow(n: int, offsets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # exact fallback for the rare boundary case
    i = np.zeros(offsets.size, dtype=np.int64)
    j = np.zeros(offsets.size, dtype=np.int64)
    for k, off in enumerate(offsets):
        row = 0
        base = 0
        while base + (n - row - 1) <= off:
            base += n - row - 1
            row += 1
        i[k] = row
        j[k] = row + 1 + (off - base)
    return i, j


def pair_arrays(df: pd.DataFrame, chart_index: Dict[int, int], cap: int, seed: int):
    """Record-weighted within-player pairs; weight = l_p / sampled_pairs."""
    rng = np.random.default_rng(seed)
    losses = df["loss"].to_numpy(np.float64)
    bids = df["beatmap_id"].to_numpy(np.int64)
    keep = np.array([int(b) in chart_index for b in bids], dtype=bool)
    df = df.loc[keep].reset_index(drop=True)
    losses = df["loss"].to_numpy(np.float64)
    items = np.array([chart_index[int(b)] for b in df["beatmap_id"]], dtype=np.int64)
    groups = [np.asarray(g) for g in df.groupby("player_id", sort=False).indices.values()]
    sizes = np.array([len(g) for g in groups], dtype=np.int64)
    c2 = sizes * (sizes - 1) // 2
    total = int(c2.sum())
    frac = 1.0 if cap <= 0 else min(1.0, cap / max(1, total))
    ia, ib, yy, ww, pp = [], [], [], [], []
    for p, g in enumerate(groups):
        n = len(g)
        if n < 2:
            continue
        m = n * (n - 1) // 2
        take = m if cap <= 0 else min(m, max(1, int(round(m * frac))))
        if take < m:
            off = np.sort(rng.choice(m, size=take, replace=False))
        else:
            off = np.arange(m, dtype=np.int64)
        ii, jj = decode_offsets(n, off)
        # guard against decoder edge cases
        if np.any(ii < 0) or np.any(jj >= n) or np.any(ii >= jj):
            ii, jj = decode_offsets_slow(n, off)
        gi = g[ii]
        gj = g[jj]
        li = losses[gi]
        lj = losses[gj]
        y = np.where(li < lj, 1.0, np.where(li == lj, 0.5, 0.0))
        ia.append(items[gi])
        ib.append(items[gj])
        yy.append(y.astype(np.float32))
        ww.append(np.full(take, n / float(take), dtype=np.float32))
        pp.append(np.full(take, p, dtype=np.int32))
    if not ia:
        raise SystemExit("no pairs")
    return (
        np.concatenate(ia).astype(np.int32),
        np.concatenate(ib).astype(np.int32),
        np.concatenate(yy),
        np.concatenate(ww),
        np.concatenate(pp),
    )


def chart_table(cache: CoreCache, lengths: Dict[int, int], chart_ids: Sequence[int], device):
    n = len(chart_ids)
    hbar = np.zeros((n, 512), dtype=np.float32)
    g = np.zeros((n, 3), dtype=np.float32)
    lens = np.zeros(n, dtype=np.int32)
    for i, bid in enumerate(chart_ids):
        nf = lengths.get(int(bid))
        if nf is None or nf <= 0:
            a, b = cache.offsets[int(bid)]
            L = int(cache._ci[a:b].max()) + 1
        else:
            L = cores_from_frames(int(nf))
        h, p = cache.chart(int(bid), L)
        P = float(p.sum())
        hbar[i] = (h * p[:, None]).sum(0) / max(P, 1.0)
        g[i] = [math.log1p(L * 0.6), math.log1p(P), float((p == 0).mean())]
        lens[i] = L
    return {
        "ids": np.asarray(chart_ids, dtype=np.int64),
        "hbar": torch.from_numpy(hbar).to(device),
        "g": torch.from_numpy(g).to(device),
        "lens": lens,
    }


def fit_mean(table, pairs, device, max_pairs: int = 200_000):
    ia, ib, y, w, _ = pairs
    n = len(y)
    if n > max_pairs:
        idx = np.random.default_rng(0).choice(n, size=max_pairs, replace=False)
        ia, ib, y, w = ia[idx], ib[idx], y[idx], w[idx]
    X = torch.cat([table["hbar"], table["g"]], dim=1).to(device)
    ia_t = torch.as_tensor(ia, device=device)
    ib_t = torch.as_tensor(ib, device=device)
    y_t = torch.as_tensor(y, device=device)
    w_t = torch.as_tensor(w, device=device)
    theta = torch.zeros(X.shape[1], device=device, requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=80, history_size=10,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logit = X[ib_t] @ theta - X[ia_t] @ theta
        loss = (w_t * F.binary_cross_entropy_with_logits(logit, y_t, reduction="none")).sum() / w_t.sum()
        loss.backward()
        return loss

    opt.step(closure)
    w0 = theta[:512].detach()
    b0 = theta[512:].detach()
    return w0, b0


def pack_segments(segs: List[Tuple[int, np.ndarray, np.ndarray, int, int]],
                  max_tokens: int, max_attn: int, max_b: int):
    ordered = sorted(segs, key=lambda s: s[4], reverse=True)
    micros, cur, cur_max = [], [], 0
    for s in ordered:
        L = max(cur_max, s[4])
        if cur and ((len(cur) + 1) * L > max_tokens or
                    (len(cur) + 1) * L * L > max_attn or len(cur) >= max_b):
            micros.append(cur)
            cur, cur_max = [], 0
            L = s[4]
        cur.append(s)
        cur_max = L
    if cur:
        micros.append(cur)
    return micros


def score_charts(backbone, table, w, b, v, cache, device, args, chart_ids: np.ndarray,
                 need_grad: bool):
    """Return x (len(chart_ids),) and z; caches h/p per chart once."""
    items = []
    segs = []
    for k, cid in enumerate(chart_ids):
        bid = int(table["ids"][cid])
        L = int(table["lens"][cid])
        h, p = cache.chart(bid, L)
        items.append((h, p))
        for start, length in segment_bounds(L):
            segs.append((k, h[start:start + length], p[start:start + length], start, length))
    micros = pack_segments(segs, args.micro_tokens, args.micro_attn, args.micro_max_b)
    zs: List[List[torch.Tensor]] = [[] for _ in items]
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        for micro in micros:
            B = len(micro)
            Lmax = max(s[4] for s in micro)
            h = torch.zeros(B, Lmax, 512, dtype=torch.float32)
            p = torch.zeros(B, Lmax, dtype=torch.float32)
            mask = torch.zeros(B, Lmax, dtype=torch.bool)
            pad = torch.ones(B, Lmax, dtype=torch.bool)
            pos = torch.zeros(B, Lmax, dtype=torch.float32)
            for i, s in enumerate(micro):
                _, hs, ps, start, length = s
                h[i, :length] = torch.from_numpy(hs)
                p[i, :length] = torch.from_numpy(ps)
                pad[i, :length] = False
                pos[i, :length] = torch.arange(start, start + length, dtype=torch.float32)
            h = h.to(device); p = p.to(device); mask = mask.to(device)
            pad = pad.to(device); pos = pos.to(device)
            if args.bf16 and device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, _, cls = backbone(h, p, mask, pad, pos)
            else:
                _, _, cls = backbone(h, p, mask, pad, pos)
            cls = cls.float()
            for i, s in enumerate(micro):
                zs[s[0]].append(cls[i])
    z = []
    for k in range(len(items)):
        if zs[k]:
            z.append(torch.stack(zs[k]).mean(0))
        else:
            z.append(torch.zeros(backbone.dim, device=device))
    z = torch.stack(z)
    cids = torch.as_tensor(chart_ids, device=device)
    x = (table["hbar"][cids] * w).sum(-1) + (table["g"][cids] * b).sum(-1) + z @ v
    return x, z


def fit_beta(x, ia, ib, y, w):
    d = (x[ib] - x[ia]).astype(np.float64)
    y = y.astype(np.float64)
    w = w.astype(np.float64)

    def nll(beta):
        z = beta * d
        return float((w * (np.logaddexp(0.0, z) - y * z)).sum() / w.sum())

    try:
        from scipy.optimize import minimize_scalar
        r = minimize_scalar(nll, bounds=(1e-4, 1e3), method="bounded")
        return float(r.x), float(r.fun)
    except Exception:
        lo, hi = -9.0, 7.0
        for _ in range(80):
            m1 = lo + (hi - lo) / 3
            m2 = hi - (hi - lo) / 3
            if nll(math.exp(m1)) < nll(math.exp(m2)):
                hi = m2
            else:
                lo = m1
        beta = math.exp((lo + hi) / 2)
        return beta, nll(beta)


def metrics(x, ia, ib, y, w, player, beta):
    d = x[ib] - x[ia]
    z = beta * d
    loss = np.logaddexp(0.0, z) - y * z
    record = float((w * loss).sum() / w.sum())
    pair = float(loss.mean())
    # macro over player segments
    uniq = np.unique(player)
    vals = []
    for p in uniq:
        m = player == p
        if m.any():
            vals.append(float(loss[m].mean()))
    macro = float(np.mean(vals)) if vals else float("nan")
    return {"record": record, "pair": pair, "macro": macro, "beta": beta, "n": int(len(y))}


def eval_split(backbone, table, w, b, v, cache, device, args, pairs, split: str, beta=None):
    ia, ib, y, wt, pp = pairs
    need = np.unique(np.concatenate([ia, ib]))
    x, _ = score_charts(backbone, table, w, b, v, cache, device, args, need, need_grad=False)
    x_full = np.zeros(len(table["ids"]), dtype=np.float32)
    x_full[need] = x.detach().cpu().numpy()
    if beta is None:
        beta, _ = fit_beta(x_full, ia, ib, y, wt)
    m = metrics(x_full, ia, ib, y, wt, pp, beta)
    return x_full, m


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    log(f"[fit] host={os.uname().nodename} job={os.environ.get('SLURM_JOB_ID','')} start={time.strftime('%F %T')}")
    log(f"[fit] args={json.dumps(vars(args), sort_keys=True)}")

    df = pd.read_parquet(args.split_table)
    lengths = load_chart_lengths(args.chart_lengths)
    caches = {s: CoreCache(args.core_cache, s) for s in ("train", "val", "test")}
    data = {}
    for s in ("train", "val", "test"):
        sub = df[df["split"] == s].copy()
        available = set(int(x) for x in caches[s].chart_ids)
        sub = sub[sub["beatmap_id"].astype(int).isin(available)].reset_index(drop=True)
        if s == "train" and args.limit_train_charts:
            keep_ids = set(caches[s].chart_ids[: args.limit_train_charts])
            sub = sub[sub["beatmap_id"].astype(int).isin(keep_ids)].reset_index(drop=True)
        if s == "val" and args.limit_val_charts:
            keep_ids = set(caches[s].chart_ids[: args.limit_val_charts])
            sub = sub[sub["beatmap_id"].astype(int).isin(keep_ids)].reset_index(drop=True)
        ids = sorted(set(int(x) for x in sub["beatmap_id"]))
        cindex = {bid: i for i, bid in enumerate(ids)}
        tab = chart_table(caches[s], lengths, ids, device)
        data[s] = {"df": sub, "table": tab, "index": cindex}
        log(f"[fit] {s}: rows={len(sub)} charts={len(ids)}")
    # standardize g on train charts
    g_mean = data["train"]["table"]["g"].mean(0)
    g_std = data["train"]["table"]["g"].std(0).clamp_min(1e-6)
    for s in data:
        data[s]["table"]["g"] = (data[s]["table"]["g"] - g_mean) / g_std

    train_pairs = pair_arrays(data["train"]["df"], data["train"]["index"], args.train_pairs, args.seed)
    val_pairs = pair_arrays(data["val"]["df"], data["val"]["index"], 0, args.seed + 1)
    test_pairs = pair_arrays(data["test"]["df"], data["test"]["index"], 0, args.seed + 2)
    log(f"[fit] pairs train={len(train_pairs[2])} val={len(val_pairs[2])} test={len(test_pairs[2])}")

    w0, b0 = fit_mean(data["train"]["table"], train_pairs, device)
    torch.save({"w": w0.cpu(), "b": b0.cpu(), "g_mean": g_mean.cpu(), "g_std": g_std.cpu()},
               out / "mean_init.pt")

    if args.arm == "mean":
        results = {}
        scores = []
        for s, pairs in (("val", val_pairs), ("test", test_pairs)):
            tab = data[s]["table"]
            x = (tab["hbar"] * w0).sum(-1) + (tab["g"] * b0).sum(-1)
            x_np = x.detach().cpu().numpy()
            ia, ib, y, wt, pp = pairs
            if s == "val":
                beta, _ = fit_beta(x_np, ia, ib, y, wt)
            m = metrics(x_np, ia, ib, y, wt, pp, beta)
            results[s] = m
            scores.append(pd.DataFrame({"beatmap_id": tab["ids"], "split": s, "score": x_np}))
            log(f"[fit] mean/{s}: {json.dumps(m)}")
        pd.concat(scores).to_parquet(out / "scores_mean.parquet", index=False)
        (out / "metrics_mean.json").write_text(json.dumps(results, indent=1) + "\n")
        (out / "DONE").write_text(time.strftime("%F %T") + "\n")
        return

    if not args.pretrain:
        raise SystemExit("--pretrain is required for --arm transformer")
    ckpt = torch.load(args.pretrain, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    backbone = CoreReadout(dim=args.dim, layers=args.layers, heads=args.heads, ff_mult=args.ff_mult, dropout=0.0)
    missing, unexpected = backbone.load_state_dict(state, strict=False)
    log(f"[fit] load pretrain missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}")
    backbone.head = nn.Identity()
    backbone.to(device)

    class FT(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.w = nn.Parameter(w0.clone())
            self.b = nn.Parameter(b0.clone())
            self.v = nn.Parameter(torch.zeros(args.dim, device=device))
            with torch.no_grad():
                self.v.normal_(0.0, 1e-3)

    model = FT().to(device)
    main_params = list(model.backbone.parameters()) + [model.v]
    opt = torch.optim.AdamW([
        {"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": [model.w, model.b], "lr": args.mean_lr, "weight_decay": 0.0},
    ])
    for p in (model.w, model.b):
        p.requires_grad_(False)
    curve = open(out / "curve.jsonl", "a", encoding="utf-8")
    best = float("inf")
    step = 0
    t0 = time.time()
    train_ia, train_ib, train_y, train_w, _ = train_pairs
    n_charts = len(data["train"]["table"]["ids"])
    while step < args.max_steps:
        idx = np.random.default_rng(args.seed + step).integers(0, len(train_y), size=args.batch_views)
        ia, ib, y, wt = train_ia[idx], train_ib[idx], train_y[idx], train_w[idx]
        unique = np.unique(np.concatenate([ia, ib]))
        # first pass: no grad
        x0, _ = score_charts(model.backbone, data["train"]["table"], model.w, model.b,
                             model.v, caches["train"], device, args, unique, need_grad=False)
        x_full = np.zeros(n_charts, dtype=np.float32)
        x_full[unique] = x0.detach().cpu().numpy()
        d = x_full[ib] - x_full[ia]
        zz = 1.0 / (1.0 + np.exp(-np.clip(d, -30, 30)))
        g_i = (zz - y) * wt
        g_i = g_i / wt.sum()
        a = np.zeros(n_charts, dtype=np.float32)
        np.add.at(a, ib, g_i)
        np.add.at(a, ia, -g_i)
        loss_val = float((wt * (np.logaddexp(0.0, d) - y * d)).sum() / wt.sum())
        opt.zero_grad(set_to_none=True)
        a_t = torch.as_tensor(a[unique], device=device)
        # Second pass in small chart chunks: the surrogate decomposes over
        # charts, so a_C can be applied chunk-by-chunk without holding the
        # whole 128-chart activation graph.
        for c0 in range(0, len(unique), args.replay_charts):
            chunk = unique[c0:c0 + args.replay_charts]
            x1, _ = score_charts(model.backbone, data["train"]["table"], model.w, model.b,
                                 model.v, caches["train"], device, args, chunk, need_grad=True)
            (a_t[c0:c0 + len(chunk)] * x1).sum().backward()
            del x1
        torch.nn.utils.clip_grad_norm_(list(model.parameters()), args.grad_clip)
        # manual lr schedule
        fac = min(1.0, (step + 1) / max(1, args.warmup))
        for grp, base in zip(opt.param_groups, [args.lr, args.mean_lr]):
            grp["lr"] = base * fac
        if step == args.freeze_mean:
            model.w.requires_grad_(True)
            model.b.requires_grad_(True)
        opt.step()
        step += 1
        if step % 50 == 0:
            log(f"[fit] step={step} loss={loss_val:.5f} lr={opt.param_groups[0]['lr']:.2e} elapsed={time.time()-t0:.0f}s")
        if step % args.val_every == 0:
            xv, mv = eval_split(model.backbone, data["val"]["table"], model.w, model.b,
                                model.v, caches["val"], device, args, val_pairs, "val")
            rec = {"step": step, "train_loss": loss_val, "val": mv, "elapsed_s": time.time() - t0}
            curve.write(json.dumps(rec) + "\n"); curve.flush()
            log(f"[fit] VAL step={step} record={mv['record']:.5f} pair={mv['pair']:.5f} macro={mv['macro']:.5f} beta={mv['beta']:.3f}")
            torch.save({"model": model.state_dict(), "step": step, "args": vars(args)}, out / "last.pt")
            if mv["record"] < best:
                best = mv["record"]
                torch.save({"model": model.state_dict(), "step": step, "args": vars(args)}, out / "best.pt")
        if step % args.save_every == 0:
            torch.save({"model": model.state_dict(), "step": step, "args": vars(args)}, out / f"step{step}.pt")
        if args.max_steps_smoke and step >= args.max_steps_smoke:
            break
    curve.close()
    # final val/test
    if (out / "best.pt").exists():
        best_ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["model"])
    xv, mv = eval_split(model.backbone, data["val"]["table"], model.w, model.b,
                        model.v, caches["val"], device, args, val_pairs, "val")
    xt, mt = eval_split(model.backbone, data["test"]["table"], model.w, model.b,
                        model.v, caches["test"], device, args, test_pairs, "test", beta=mv["beta"])
    scores = []
    for s, tab, x in (("val", data["val"]["table"], xv), ("test", data["test"]["table"], xt)):
        scores.append(pd.DataFrame({"beatmap_id": tab["ids"], "split": s, "score": x}))
    pd.concat(scores).to_parquet(out / "scores_transformer.parquet", index=False)
    (out / "metrics_transformer.json").write_text(json.dumps({"val": mv, "test": mt}, indent=1) + "\n")
    (out / "DONE").write_text(time.strftime("%F %T") + "\n")
    log(f"[fit] DONE best_val={best:.5f} steps={step} elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
