#!/usr/bin/env python
"""S1: fine-tune the upper U + s head for S = A(d+s), with d fixed (E2).

Warm start: U <- pretrain/best.pt, s head <- first-round w_s, d <- w_e2.
Loss: record-weighted BT on threshold-pooled x_C + anchors to the S0 model.
Forward all cores (the active set is data-dependent); the replay pass
backprops sum_C a_C x_C.  Charts are encoded in small chunks to bound memory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from dcr.core_readout import (  # noqa: E402
    CoreCache, CoreReadout, cores_from_frames, load_chart_lengths, segment_bounds,
)
from dcr.threshold_pool import threshold_pool  # noqa: E402
from fit_core_readout import fit_beta, metrics, pair_arrays  # noqa: E402

DIM = 512
DELTA = 0.035


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--core-cache", default="data/processed/h4c_a20d_core_states")
    ap.add_argument("--prefix-cache", default="data/processed/h4c_a20d_prefix_states")
    ap.add_argument("--chart-lengths", default="data/processed/h4c_a20d_window_notes.parquet")
    ap.add_argument("--split-table", default="data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--pretrain", required=True)
    ap.add_argument("--w-d", required=True)
    ap.add_argument("--w-s", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-charts", type=int, default=128)
    ap.add_argument("--grad-charts", type=int, default=16)
    ap.add_argument("--train-pairs", type=int, default=2_000_000)
    ap.add_argument("--lr-u", type=float, default=3e-5)
    ap.add_argument("--lr-s", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--anchor-s", type=float, default=1e-3)
    ap.add_argument("--anchor-x", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--micro-tokens", type=int, default=16384)
    ap.add_argument("--micro-attn", type=int, default=16_777_216)
    ap.add_argument("--micro-max-b", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--limit-train-charts", type=int, default=0)
    ap.add_argument("--max-train-cores", type=int, default=0)
    ap.add_argument("--limit-val-charts", type=int, default=0)
    ap.add_argument("--max-steps-smoke", type=int, default=0)
    return ap.parse_args(argv)


def log(msg):
    print(msg, flush=True)


def load_prefix(root: Path, split: str, core_index: pd.DataFrame):
    z = np.memmap(root / split / "h.bin", dtype=np.float16, mode="r").reshape(-1, DIM)
    idx = pd.read_parquet(root / split / "index.parquet")
    if len(idx) > len(core_index):
        raise SystemExit(f"{split}: prefix rows {len(idx)} > core rows {len(core_index)}")
    core_sub = core_index.iloc[: len(idx)].reset_index(drop=True)
    for col in ("beatmap_id", "core_idx"):
        if not np.array_equal(idx[col].to_numpy(), core_sub[col].to_numpy()):
            raise SystemExit(f"{split}: prefix/core index mismatch on {col}")
    return z


def chart_data(cache: CoreCache, lengths, bids):
    out = []
    for bid in bids:
        nf = lengths.get(int(bid))
        if nf is None or nf <= 0:
            a, b = cache.offsets[int(bid)]
            L = int(cache._ci[a:b].max()) + 1
        else:
            L = cores_from_frames(int(nf))
        h, p = cache.chart(int(bid), L)
        out.append((int(bid), h, p))
    return out


def pack_items(items, max_tokens, max_attn, max_b):
    ordered = sorted(items, key=lambda s: s[4], reverse=True)
    batches, cur, cur_max = [], [], 0
    for s in ordered:
        L = max(cur_max, s[4])
        if cur and ((len(cur) + 1) * L > max_tokens or
                    (len(cur) + 1) * L * L > max_attn or len(cur) >= max_b):
            batches.append(cur)
            cur, cur_max = [], 0
            L = s[4]
        cur.append(s)
        cur_max = L
    if cur:
        batches.append(cur)
    return batches


def encode_charts(U, charts, device, args, need_grad):
    items = []
    for k, (bid, h, p) in enumerate(charts):
        L = h.shape[0]
        for start, length in segment_bounds(L):
            items.append((k, h[start:start + length], p[start:start + length], start, length))
    batches = pack_items(items, args.micro_tokens, args.micro_attn, args.micro_max_b)
    zs = [[] for _ in charts]
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        for batch in batches:
            B = len(batch)
            Lmax = max(s[4] for s in batch)
            h = torch.zeros(B, Lmax, DIM, dtype=torch.float32)
            p = torch.zeros(B, Lmax, dtype=torch.float32)
            pad = torch.ones(B, Lmax, dtype=torch.bool)
            pos = torch.zeros(B, Lmax, dtype=torch.float32)
            for i, s in enumerate(batch):
                k, hs, ps, start, length = s
                h[i, :length] = torch.from_numpy(hs)
                p[i, :length] = torch.from_numpy(ps)
                pad[i, :length] = False
                pos[i, :length] = torch.arange(start, start + length, dtype=torch.float32)
            h = h.to(device); p = p.to(device); pad = pad.to(device); pos = pos.to(device)
            mask = torch.zeros_like(p, dtype=torch.bool)
            if args.bf16 and device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, core, _ = U(h, p, mask, pad, pos, causal=True)
            else:
                _, core, _ = U(h, p, mask, pad, pos, causal=True)
            core = core.float()
            for i, s in enumerate(batch):
                k, hs, ps, start, length = s
                zs[k].append(core[i, :length])
    out = []
    for k, (bid, h, p) in enumerate(charts):
        z = torch.cat(zs[k], dim=0) if zs[k] else torch.zeros(h.shape[0], DIM, device=device)
        out.append((z, torch.from_numpy(h).to(device), torch.from_numpy(p).to(device)))
    return out


def pool_chunk(enc, w_d, w_s, device):
    B = len(enc)
    Lmax = max(int(z.shape[0]) for z, h, p in enc)
    Z = torch.zeros(B, Lmax, DIM, device=device)
    H = torch.zeros(B, Lmax, DIM, device=device)
    P = torch.zeros(B, Lmax, device=device)
    for i, (z, h, p) in enumerate(enc):
        n = int(z.shape[0])
        Z[i, :n] = z
        H[i, :n] = h
        P[i, :n] = p
    D = H @ w_d
    S = Z @ w_s
    x, active, _ = threshold_pool(D + S, P, delta=DELTA)
    return x, S, D, P, active


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    log(f"[s1] host={os.uname().nodename} start={time.strftime('%F %T')}")
    log(f"[s1] args={json.dumps(vars(args), sort_keys=True)}")

    df = pd.read_parquet(args.split_table)
    lengths = load_chart_lengths(args.chart_lengths)
    caches = {s: CoreCache(args.core_cache, s) for s in ("train", "val", "test")}
    data = {}
    for s in ("train", "val", "test"):
        sub = df[df["split"] == s].copy()
        available = set(int(x) for x in caches[s].chart_ids)
        sub = sub[sub["beatmap_id"].astype(int).isin(available)].reset_index(drop=True)
        ids = sorted(set(int(x) for x in sub["beatmap_id"]))
        if s == "train" and args.limit_train_charts:
            ids = ids[: args.limit_train_charts]
            sub = sub[sub["beatmap_id"].isin(ids)].reset_index(drop=True)
        if s == "val" and args.limit_val_charts:
            ids = ids[: args.limit_val_charts]
            sub = sub[sub["beatmap_id"].isin(ids)].reset_index(drop=True)
        charts = chart_data(caches[s], lengths, ids)
        if s == "train" and args.max_train_cores:
            keep = [i for i, (bid, h, p) in enumerate(charts) if h.shape[0] <= args.max_train_cores]
            ids = [ids[i] for i in keep]
            charts = [charts[i] for i in keep]
            sub = sub[sub["beatmap_id"].isin(ids)].reset_index(drop=True)
        cindex = {bid: i for i, bid in enumerate(ids)}
        data[s] = {"df": sub, "ids": ids, "index": cindex, "charts": charts}
        log(f"[s1] {s}: rows={len(sub)} charts={len(ids)}")

    train_pairs = pair_arrays(data["train"]["df"], data["train"]["index"], args.train_pairs, args.seed)
    val_pairs = pair_arrays(data["val"]["df"], data["val"]["index"], 0, args.seed + 1)
    log(f"[s1] pairs train={len(train_pairs[2])} val={len(val_pairs[2])}")

    ck = torch.load(args.pretrain, map_location="cpu", weights_only=False)
    state = ck["model"] if "model" in ck else ck
    U = CoreReadout(dim=DIM, layers=12, heads=8, ff_mult=4, dropout=0.0)
    miss, unexp = U.load_state_dict(state, strict=False)
    log(f"[s1] load pretrain missing={list(miss)[:5]} unexpected={list(unexp)[:5]}")
    U.head = torch.nn.Identity()
    U.to(device)
    w_d = torch.from_numpy(np.load(args.w_d).astype(np.float32)).to(device)
    w_s0 = torch.from_numpy(np.load(args.w_s).astype(np.float32)).to(device)
    w_s = torch.nn.Parameter(w_s0.clone())

    z0 = load_prefix(Path(args.prefix_cache), "train",
                     pd.read_parquet(Path(args.core_cache) / "train" / "index.parquet"))
    s0_cache = {}
    w_s0_np = w_s0.detach().cpu().numpy()
    for bid, h, p in data["train"]["charts"]:
        a, b = caches["train"].offsets[int(bid)]
        ci = caches["train"]._ci[a:b]
        s0_dense = np.zeros(h.shape[0], np.float32)
        zz = np.asarray(z0[a:b], np.float32)
        s0_dense[ci] = zz @ w_s0_np
        s0_cache[int(bid)] = s0_dense
    log(f"[s1] s0 anchor charts={len(s0_cache)}")

    params = [p for p in U.parameters()] + [w_s]
    opt = torch.optim.AdamW([
        {"params": list(U.parameters()), "lr": args.lr_u, "weight_decay": args.weight_decay},
        {"params": [w_s], "lr": args.lr_s, "weight_decay": 0.0},
    ])
    curve = open(out / "curve.jsonl", "a", encoding="utf-8")
    step = 0
    t0 = time.time()
    t_pass1 = 0.0; t_pass2 = 0.0; t_enc = 0.0; t_pool = 0.0; t_bwd = 0.0
    ia_all, ib_all, y_all, w_all, _ = train_pairs

    def eval_split(split, pairs, beta=None, load_best=False):
        if load_best and (out / "best.pt").exists():
            b = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
            U.load_state_dict(b["U"]); w_s.data.copy_(b["w_s"].to(device))
        charts = data[split]["charts"]
        U.eval()
        xs = np.zeros(len(charts), np.float32)
        with torch.no_grad():
            enc = encode_charts(U, charts, device, args, need_grad=False)
            for c0 in range(0, len(charts), 64):
                c1 = min(len(charts), c0 + 64)
                xc, _, _, _, _ = pool_chunk(enc[c0:c1], w_d, w_s, device)
                xs[c0:c1] = xc.detach().cpu().numpy()
        ia, ib, y, wt, pp = pairs
        if beta is None:
            beta, _ = fit_beta(xs, ia, ib, y, wt)
        m = metrics(xs, ia, ib, y, wt, pp, beta)
        U.train()
        return xs, m, beta

    xv0, mv0, beta0 = eval_split("val", val_pairs)
    log(f"[s1] S0 val record={mv0['record']:.5f} pair={mv0['pair']:.5f} macro={mv0['macro']:.5f}")
    (out / "s0_val.json").write_text(json.dumps({"metrics": mv0}, indent=1) + "\n")
    best = float(mv0["record"])
    torch.save({"U": U.state_dict(), "w_s": w_s.detach().cpu(), "step": 0, "args": vars(args)},
               out / "best.pt")

    while step < args.steps:
        idx = np.random.default_rng(args.seed + step).integers(0, len(y_all), size=args.batch_charts)
        ia, ib, y, wt = ia_all[idx], ib_all[idx], y_all[idx], w_all[idx]
        unique = np.unique(np.concatenate([ia, ib]))
        charts = [data["train"]["charts"][int(k)] for k in unique]
        _t = time.time()
        U.eval()
        with torch.no_grad():
            enc = encode_charts(U, charts, device, args, need_grad=False)
            xs = np.zeros(len(charts), np.float32)
            for c0 in range(0, len(charts), 32):
                c1 = min(len(charts), c0 + 32)
                xc, _, _, _, _ = pool_chunk(enc[c0:c1], w_d, w_s, device)
                xs[c0:c1] = xc.detach().cpu().numpy()
        t_pass1 += time.time() - _t
        _t = time.time()
        loc = {int(c): k for k, c in enumerate(unique)}
        ia_l = np.array([loc[int(c)] for c in ia]); ib_l = np.array([loc[int(c)] for c in ib])
        d = xs[ib_l] - xs[ia_l]
        loss_val = float((wt * (np.logaddexp(0.0, d) - y * d)).sum() / wt.sum())
        a = (1.0 / (1.0 + np.exp(-np.clip(d, -30, 30))) - y) * wt / wt.sum()
        a_chart = np.zeros(len(charts), np.float32)
        np.add.at(a_chart, ib_l, a); np.add.at(a_chart, ia_l, -a)
        U.train()
        opt.zero_grad(set_to_none=True)
        anc_s_num = 0.0; anc_den = 0.0; anc_x_num = 0.0
        act_mass_num = 0.0; core_num = 0.0
        last = None
        for c0 in range(0, len(charts), args.grad_charts):
            c1 = min(len(charts), c0 + args.grad_charts)
            _ta = time.time()
            enc_c = encode_charts(U, charts[c0:c1], device, args, need_grad=True)
            _tb = time.time(); t_enc += _tb - _ta
            x, S, D, P, active = pool_chunk(enc_c, w_d, w_s, device)
            _tc = time.time(); t_pool += _tc - _tb
            a_t = torch.from_numpy(a_chart[c0:c1]).to(device)
            loss = (a_t * x).sum()
            S0 = torch.zeros_like(S)
            for j in range(c1 - c0):
                bid = data["train"]["ids"][int(unique[c0 + j])]
                s0v = torch.from_numpy(s0_cache[bid]).to(device)
                S0[j, :s0v.numel()] = s0v
            mask = P > 0
            denom = mask.sum().clamp_min(1.0)
            anchor_s = (((S - S0) ** 2) * mask).sum() / denom
            x0, _, _ = threshold_pool(D + S0, P, delta=DELTA)
            anchor_x = ((x - x0) ** 2).mean()
            loss = loss + args.anchor_s * anchor_s + args.anchor_x * anchor_x
            loss.backward()
            t_bwd += time.time() - _tc
            anc_s_num += float(anchor_s) * (c1 - c0); anc_den += (c1 - c0)
            anc_x_num += float(anchor_x) * (c1 - c0)
            act_mass_num += float((P * active.to(P.dtype)).sum()); core_num += float(P.sum())
            last = (S, D, P, active)
        t_pass2 += time.time() - _t
        gnorm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        w_prev = w_s.detach().clone()
        fac = min(1.0, (step + 1) / max(1, args.warmup))
        for grp, base in zip(opt.param_groups, [args.lr_u, args.lr_s]):
            grp["lr"] = base * fac
        opt.step()
        dw_s = float((w_s.detach() - w_prev).norm())
        step += 1
        if step % args.log_every == 0:
            with torch.no_grad():
                S, D, P, active = last
                m = P > 0
                sv = S[m]; dv = D[m]
                sm = float(sv.mean()); sd = float(sv.std())
                sv_c = sv - sv.mean(); dv_c = dv - dv.mean()
                corr = float((sv_c * dv_c).mean() / (sv_c.std() * dv_c.std() + 1e-12))
            log(f"[s1] step={step} bt={loss_val:.5f} anc_s={anc_s_num/max(1,anc_den):.6f} "
                f"anc_x={anc_x_num/max(1,anc_den):.6f} gnorm={float(gnorm):.3f} "
                f"|ws|={float(w_s.norm()):.4f} dws={dw_s:.2e} s_mean={sm:.3f} s_std={sd:.3f} "
                f"corr={corr:.3f} act_mass={act_mass_num/max(1e-9,core_num):.3f} "
                f"lr={opt.param_groups[0]['lr']:.2e} p1={t_pass1/args.log_every:.2f}s "
                f"p2={t_pass2/args.log_every:.2f}s enc={t_enc/args.log_every:.2f}s "
                f"pool={t_pool/args.log_every:.2f}s bwd={t_bwd/args.log_every:.2f}s "
                f"elapsed={time.time()-t0:.0f}s")
            t_pass1 = 0.0; t_pass2 = 0.0; t_enc = 0.0; t_pool = 0.0; t_bwd = 0.0
        if step % args.val_every == 0:
            xv, mv, beta = eval_split("val", val_pairs)
            rec = {"step": step, "train_loss": loss_val, "val": mv, "elapsed_s": time.time() - t0,
                   "anc_s": anc_s_num / max(1, anc_den), "anc_x": anc_x_num / max(1, anc_den),
                   "gnorm": float(gnorm), "ws_norm": float(w_s.norm())}
            curve.write(json.dumps(rec) + "\n"); curve.flush()
            log(f"[s1] VAL step={step} record={mv['record']:.5f} pair={mv['pair']:.5f} macro={mv['macro']:.5f} beta={beta:.3f}")
            torch.save({"U": U.state_dict(), "w_s": w_s.detach().cpu(), "step": step, "args": vars(args)}, out / "last.pt")
            if mv["record"] < best:
                best = mv["record"]
                torch.save({"U": U.state_dict(), "w_s": w_s.detach().cpu(), "step": step, "args": vars(args)}, out / "best.pt")
        if step % args.save_every == 0:
            torch.save({"U": U.state_dict(), "w_s": w_s.detach().cpu(), "step": step, "args": vars(args)}, out / f"step{step}.pt")
        if args.max_steps_smoke and step >= args.max_steps_smoke:
            break
    curve.close()
    xv, mv, beta = eval_split("val", val_pairs, load_best=True)
    (out / "metrics_s1.json").write_text(json.dumps({"val": mv, "beta": beta, "best": best}, indent=1) + "\n")
    (out / "DONE").write_text(time.strftime("%F %T") + "\n")
    log(f"[s1] DONE best_val={best:.5f} steps={step} elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
