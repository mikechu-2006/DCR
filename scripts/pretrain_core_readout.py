#!/usr/bin/env python
"""Same-input masked-core pretraining for the 512-d upper Transformer.

One sample = one <=1024-core chart segment.  A random ~20% of slots is masked
with contiguous 1/2/4-slot spans; only masked *judged* cores are reconstructed
against the frozen, train-standardized 512-d h_i.  The script writes a per-epoch
curve, last/best checkpoints and (every N epochs) an epoch checkpoint so the
40-epoch convergence decision is auditable.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "data2vec_main"))

from dcr.core_readout import (  # noqa: E402
    DIM,
    MAX_SEGMENT,
    CoreCache,
    CoreReadout,
    build_segments,
    load_chart_lengths,
    segment_bounds,
    split_segments,
    span_mask,
)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--core-cache", default="data/processed/h4c_a20d_core_states")
    ap.add_argument("--chart-lengths", default="data/processed/h4c_a20d_window_notes.parquet")
    ap.add_argument("--split-table", default="data/processed/step1_h4c_s1.parquet")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-segments", type=int, default=128)
    ap.add_argument("--micro-tokens", type=int, default=4096)
    ap.add_argument("--micro-attn", type=int, default=4_194_304)
    ap.add_argument("--micro-max-b", type=int, default=16)
    ap.add_argument("--dim", type=int, default=DIM)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff-mult", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ratio", type=float, default=0.20)
    ap.add_argument("--spans", default="1,2,4")
    ap.add_argument("--val-mod", type=int, default=20)
    ap.add_argument("--val-segments", type=int, default=256)
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--stats-rows", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--resume", default="")
    return ap.parse_args(argv)


def log(msg: str):
    print(msg, flush=True)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_items(
    cache: CoreCache,
    segments: Sequence[Tuple[int, int, int, int]],
    ratio: float,
    spans: Sequence[int],
    rng: np.random.Generator,
    fixed_mask: bool = False,
) -> List[dict]:
    items: List[dict] = []
    for bid, start, length, _chart_len in segments:
        h, p = cache.chart(int(bid), int(start) + int(length))
        h = h[int(start) : int(start) + int(length)]
        p = p[int(start) : int(start) + int(length)]
        if fixed_mask:
            seed = zlib.crc32(f"{int(bid)}:{int(start)}".encode("utf-8")) & 0xFFFFFFFF
            mrng = np.random.default_rng(seed)
        else:
            mrng = rng
        mask = span_mask(mrng, length, ratio=ratio, span_choices=spans, p=p)
        target = mask & (p > 0)
        n_target = int(target.sum())
        if n_target == 0:
            continue
        pos = np.arange(int(start), int(start) + int(length), dtype=np.float32)
        items.append(
            {
                "h": h,
                "p": p,
                "mask": mask,
                "pos": pos,
                "length": int(length),
                "n_target": n_target,
            }
        )
    return items


def pack_micro(
    items: Sequence[dict], max_tokens: int, max_attn: int, max_b: int
) -> List[List[dict]]:
    ordered = sorted(items, key=lambda d: d["length"], reverse=True)
    micros: List[List[dict]] = []
    cur: List[dict] = []
    cur_max = 0
    for it in ordered:
        length = max(cur_max, it["length"])
        if cur and (
            (len(cur) + 1) * length > max_tokens
            or (len(cur) + 1) * length * length > max_attn
            or len(cur) >= max_b
        ):
            micros.append(cur)
            cur = []
            cur_max = 0
            length = it["length"]
        cur.append(it)
        cur_max = length
    if cur:
        micros.append(cur)
    return micros


def collate(micro: Sequence[dict], dim: int, device: torch.device):
    b = len(micro)
    lmax = max(it["length"] for it in micro)
    h = torch.zeros(b, lmax, DIM, dtype=torch.float32)
    p = torch.zeros(b, lmax, dtype=torch.float32)
    mask = torch.zeros(b, lmax, dtype=torch.bool)
    pad = torch.ones(b, lmax, dtype=torch.bool)
    pos = torch.zeros(b, lmax, dtype=torch.float32)
    for i, it in enumerate(micro):
        n = int(it["length"])
        h[i, :n] = torch.from_numpy(it["h"])
        p[i, :n] = torch.from_numpy(it["p"])
        mask[i, :n] = torch.from_numpy(it["mask"])
        pad[i, :n] = False
        pos[i, :n] = torch.from_numpy(it["pos"])
    return (
        h.to(device, non_blocking=True),
        p.to(device, non_blocking=True),
        mask.to(device, non_blocking=True),
        pad.to(device, non_blocking=True),
        pos.to(device, non_blocking=True),
    )


def autocast_ctx(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def save_ckpt(path: Path, model, opt, sched, args, h_mean, h_std, epoch, step, val_mse, val_cos):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "args": vars(args),
            "h_mean": h_mean,
            "h_std": h_std,
            "epoch": int(epoch),
            "step": int(step),
            "val_mse": float(val_mse),
            "val_cos": float(val_cos),
        },
        path,
    )


def evaluate(model, cache, segments, h_mean, h_std, args, device, max_segments: int):
    model.eval()
    segs = list(segments[:max_segments])
    items = build_items(
        cache, segs, args.ratio, [int(x) for x in args.spans.split(",")], np.random.default_rng(0),
        fixed_mask=True,
    )
    if not items:
        return float("nan"), float("nan"), 0
    total = sum(it["n_target"] for it in items)
    mse_sum = 0.0
    cos_sum = 0.0
    n_obs = 0
    dim = args.dim
    mean_t = torch.as_tensor(h_mean, device=device).view(1, 1, -1)
    std_t = torch.as_tensor(h_std, device=device).view(1, 1, -1)
    with torch.no_grad():
        for micro in pack_micro(items, args.micro_tokens, args.micro_attn, args.micro_max_b):
            h, p, mask, pad, pos = collate(micro, dim, device)
            with autocast_ctx(device, args.bf16):
                pred, _, _ = model(h, p, mask, pad, pos)
            sel = mask & (p > 0)
            target = (h[sel] - mean_t) / std_t
            pred = pred[sel].float()
            err = (pred - target).float()
            mse_sum += float((err * err).sum())
            cos_sum += float(F.cosine_similarity(pred, target, dim=-1).sum())
            n_obs += int(sel.sum())
    return mse_sum / max(1, n_obs * DIM), cos_sum / max(1, n_obs), n_obs


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    spans = [int(x) for x in args.spans.split(",")]
    log(f"[pretrain] host={os.uname().nodename} job={os.environ.get('SLURM_JOB_ID','')} start={time.strftime('%F %T')}")
    log(f"[pretrain] args={json.dumps(vars(args), sort_keys=True)}")

    cache = CoreCache(args.core_cache, "train")
    if args.limit_charts:
        cache.chart_ids = cache.chart_ids[: args.limit_charts]
    lengths = load_chart_lengths(args.chart_lengths)
    segments = build_segments(cache, lengths, MAX_SEGMENT)
    train_segs, val_segs = split_segments(segments, args.split_table, args.val_mod)
    log(f"[pretrain] cache charts={len(cache.chart_ids)} rows={cache.n_rows} segments={len(segments)} train={len(train_segs)} val={len(val_segs)}")

    h_mean, h_std = cache.h_stats(max_rows=args.stats_rows)
    np.save(out / "h_mean.npy", h_mean)
    np.save(out / "h_std.npy", h_std)
    log(f"[pretrain] h_stats mean_norm={float(np.linalg.norm(h_mean)):.3f} std_mean={float(h_std.mean()):.4f}")

    model = CoreReadout(
        dim=args.dim, layers=args.layers, heads=args.heads,
        ff_mult=args.ff_mult, dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"[pretrain] params={n_params/1e6:.3f}M dim={args.dim} layers={args.layers} heads={args.heads} ff={args.dim*args.ff_mult}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_segs) / args.batch_segments))
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * args.warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / float(max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    start_epoch = 0
    start_step = 0
    best_val = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0))
        start_step = int(ckpt.get("step", 0))
        best_val = float(ckpt.get("val_mse", float("inf")))
        log(f"[pretrain] resumed {args.resume} epoch={start_epoch} step={start_step} best_val={best_val:.5f}")

    config = {
        "args": vars(args),
        "params": n_params,
        "segments": len(segments),
        "train_segments": len(train_segs),
        "val_segments": len(val_segs),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup": warmup,
        "cache_rows": cache.n_rows,
        "cache_charts": len(cache.chart_ids),
        "git": subprocess.run(["git", "-C", str(_REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip(),
    }
    (out / "config.json").write_text(json.dumps(config, indent=1, default=str) + "\n")
    curve = open(out / "pretrain_curve.jsonl", "a", encoding="utf-8")
    step = start_step
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        order = np.random.default_rng(args.seed + 1000 + epoch).permutation(len(train_segs))
        run_mse = 0.0
        run_cos = 0.0
        run_n = 0
        run_batches = 0
        for i in range(0, len(train_segs), args.batch_segments):
            batch = [train_segs[int(j)] for j in order[i : i + args.batch_segments]]
            items = build_items(
                cache, batch, args.ratio, spans,
                np.random.default_rng(args.seed + 100000 + step),
            )
            if not items:
                continue
            total_targets = sum(it["n_target"] for it in items)
            micros = pack_micro(items, args.micro_tokens, args.micro_attn, args.micro_max_b)
            opt.zero_grad(set_to_none=True)
            mean_t = torch.as_tensor(h_mean, device=device).view(1, 1, -1)
            std_t = torch.as_tensor(h_std, device=device).view(1, 1, -1)
            batch_mse = 0.0
            batch_cos = 0.0
            batch_n = 0
            for micro in micros:
                h, p, mask, pad, pos = collate(micro, args.dim, device)
                with autocast_ctx(device, args.bf16):
                    pred, _, _ = model(h, p, mask, pad, pos)
                sel = mask & (p > 0)
                target = (h[sel] - mean_t) / std_t
                pred_f = pred[sel].float()
                err = pred_f - target
                mse_sum = (err * err).sum()
                loss = mse_sum / float(total_targets * h.shape[-1])
                loss.backward()
                batch_mse += float((err * err).sum().detach())
                batch_cos += float(F.cosine_similarity(pred_f, target, dim=-1).sum().detach())
                batch_n += int(sel.sum())
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            step += 1
            run_mse += batch_mse
            run_cos += batch_cos
            run_n += batch_n
            run_batches += 1
            if args.log_every and step % args.log_every == 0:
                log(f"[pretrain] ep={epoch+1} step={step} lr={sched.get_last_lr()[0]:.3e} "
                    f"train_mse={batch_mse/max(1,batch_n*DIM):.5f} "
                    f"cos={batch_cos/max(1,batch_n):.4f} n={batch_n} "
                    f"micros={len(micros)} elapsed={time.time()-t0:.0f}s")
            if args.max_steps and step >= args.max_steps:
                log("[pretrain] max-steps reached")
                break
        val_mse, val_cos, val_n = evaluate(
            model, cache, val_segs, h_mean, h_std, args, device, args.val_segments
        )
        train_mse = run_mse / max(1, run_n * DIM)
        train_cos = run_cos / max(1, run_n)
        rec = {
            "kind": "epoch",
            "epoch": epoch + 1,
            "step": step,
            "train_mse": train_mse,
            "train_cos": train_cos,
            "val_mse": val_mse,
            "val_cos": val_cos,
            "val_n": val_n,
            "lr": sched.get_last_lr()[0],
            "elapsed_s": time.time() - t0,
        }
        curve.write(json.dumps(rec) + "\n")
        curve.flush()
        log(f"[pretrain] EPOCH {epoch+1}/{args.epochs} step={step} "
            f"train_mse={train_mse:.5f} train_cos={train_cos:.4f} "
            f"val_mse={val_mse:.5f} val_cos={val_cos:.4f} val_n={val_n} "
            f"elapsed={time.time()-t0:.0f}s")
        save_ckpt(out / "last.pt", model, opt, sched, args, h_mean, h_std, epoch + 1, step, val_mse, val_cos)
        if val_mse == val_mse and val_mse < best_val:
            best_val = val_mse
            save_ckpt(out / "best.pt", model, opt, sched, args, h_mean, h_std, epoch + 1, step, val_mse, val_cos)
        if args.save_every and (epoch + 1) % args.save_every == 0:
            save_ckpt(out / f"ep{epoch+1:03d}.pt", model, opt, sched, args, h_mean, h_std, epoch + 1, step, val_mse, val_cos)
        if args.max_steps and step >= args.max_steps:
            break
    curve.close()
    (out / "DONE").write_text(time.strftime("%F %T") + "\n")
    log(f"[pretrain] DONE best_val={best_val:.5f} steps={step} elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
