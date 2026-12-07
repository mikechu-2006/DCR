#!/usr/bin/env python3
"""Pretrain a full-chart dense or local+global transformer with data2vec.

All arms use the same manifest, mask sampler, token budget and objective.  The
only changes are width / attention connectivity / global feedback.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.charts import ChartStore  # noqa: E402
from d2v_main.config import load_config  # noqa: E402
from d2v_main.masking import mask_ratio, span_mask  # noqa: E402
from dcr.full_chart_data import build_roll  # noqa: E402
from dcr.full_chart_encoder import EMAState, FullChartModel  # noqa: E402
from step2_chart_encoder import ChartCache  # noqa: E402

ARMS = {
    "d256": dict(dim=256, layers=8, heads=8, ff_mult=4, conv_hidden=256,
                 local_layers=0, global_tokens=0, global_feedback=True),
    "s256g": dict(dim=256, layers=8, heads=8, ff_mult=4, conv_hidden=256,
                  local_layers=4, global_tokens=32, global_feedback=True),
    "s256l": dict(dim=256, layers=8, heads=8, ff_mult=4, conv_hidden=256,
                  local_layers=4, global_tokens=32, global_feedback=False),
    "s512g": dict(dim=512, layers=8, heads=8, ff_mult=4, conv_hidden=256,
                  local_layers=4, global_tokens=32, global_feedback=True),
    "s512l": dict(dim=512, layers=8, heads=8, ff_mult=4, conv_hidden=256,
                  local_layers=4, global_tokens=32, global_feedback=False),
}


def log(msg: str) -> None:
    print(f"[fc-pretrain] {msg}", flush=True)


def jsonable(d):
    out = {}
    for k, v in d.items():
        out[k] = str(v) if isinstance(v, Path) else v
    return out


class SegDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, spec: ChannelSpec, frame_hz: int,
                 sigma_ms: float):
        self.rows = rows.reset_index(drop=True)
        ids = sorted(int(x) for x in self.rows.beatmap_id.unique())
        self.store = ChartStore(ROOT / "data/osu_cache", ids=ids)
        self.cache = ChartCache(self.store, frame_hz, 800, sigma_ms, 100, spec=spec)
        self.frame_hz = int(frame_hz)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        bid = int(r.beatmap_id)
        x = build_roll(self.cache, bid, int(r.start_frame), int(r.end_frame))
        if x is None:
            raise RuntimeError(f"empty roll for {bid}")
        frames = int(x.shape[1])
        return {
            "x": torch.from_numpy(x),
            "valid_len": int((frames + 1) // 2),
            "bid": bid,
            "seg": int(r.segment_idx),
        }


def collate(batch):
    max_frames = max(int(b["x"].shape[1]) for b in batch)
    max_tokens = (max_frames + 1) // 2
    max_frames = 2 * max_tokens
    c = int(batch[0]["x"].shape[0])
    x = torch.zeros(len(batch), c, max_frames, dtype=torch.float32)
    valid = torch.zeros(len(batch), dtype=torch.long)
    bids = torch.zeros(len(batch), dtype=torch.long)
    segs = torch.zeros(len(batch), dtype=torch.long)
    for i, b in enumerate(batch):
        f = int(b["x"].shape[1])
        x[i, :, :f] = b["x"]
        valid[i] = int(b["valid_len"])
        bids[i] = int(b["bid"])
        segs[i] = int(b["seg"])
    return {"x": x, "valid_len": valid, "bid": bids, "seg": segs,
            "max_tokens": max_tokens}


def teacher_params(model):
    ps = list(model.teacher_blocks.parameters()) + list(model.teacher_norm.parameters())
    if model.teacher_globals is not None:
        ps.append(model.teacher_globals)
    return ps


def student_ema_params(model):
    ps = list(model.blocks.parameters()) + list(model.norm.parameters())
    if model.student_globals is not None:
        ps.append(model.student_globals)
    return ps


def lr_at(step: int, total: int, base: float, warmup: int, min_ratio: float = 0.01) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    p = min(1.0, max(0.0, p))
    return base * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p)))


def make_mask(valid: torch.Tensor, max_tokens: int, seed: int,
              mask_prob: float, mask_length: int, device) -> torch.Tensor:
    gen = torch.Generator().manual_seed(int(seed))
    m = span_mask(valid.detach().cpu(), int(max_tokens), mask_prob,
                  mask_length, generator=gen).to(device)
    vt = torch.arange(int(max_tokens), device=device)[None, :] < valid[:, None]
    return m & vt


def validate(model, loader, device, max_steps: int = 0) -> float:
    model.eval()
    total = 0.0
    seen = 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if max_steps and bi >= max_steps:
                break
            x = batch["x"].to(device, non_blocking=True)
            valid = batch["valid_len"].to(device)
            mt = int(batch["max_tokens"])
            m = make_mask(valid, mt, 12345 + bi, 0.065, 10, device)
            if not bool(m.any()):
                continue
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                out, _, _ = model.forward_student(x, valid, m)
                tlayers = model.forward_teacher(x, valid)
                target = model.target(tlayers, m)
                pred = model.predict(out, m)
                loss = F.smooth_l1_loss(pred.float(), target.float(), beta=1.0,
                                        reduction="sum")
            n = int(m.sum())
            total += float(loss)
            seen += n
    model.train()
    return total / max(1, seen)


def save_ckpt(path: Path, model, opt, ema, step: int, epoch: int, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "ema": ema.state_dict(), "step": int(step), "epoch": int(epoch),
                "args": vars(args), "cfg": vars(args)}, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--config", type=Path,
                    default=ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--mask-prob", type=float, default=0.065)
    ap.add_argument("--mask-length", type=int, default=10)
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--ema-start", type=float, default=0.999)
    ap.add_argument("--ema-end", type=float, default=0.9999)
    ap.add_argument("--ema-anneal-steps", type=int, default=30000)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--limit-steps", type=int, default=0)
    ap.add_argument("--val-limit-batches", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-bf16", action="store_true")
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        log("WARNING: CUDA not available; this script is intended for GPU")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = load_config(args.config)
    spec = ChannelSpec.from_config(cfg)
    frame_hz = int(cfg["data"]["frame_hz"])
    sigma_ms = float(cfg["data"]["gaussian_sigma_ms"])
    manifest = pd.read_parquet(args.manifest)
    fit = manifest[manifest.pretrain_split == "fit"].copy()
    val = manifest[manifest.pretrain_split == "val"].copy()
    if args.limit_charts:
        keep = set(sorted(fit.beatmap_id.unique())[: args.limit_charts])
        fit = fit[fit.beatmap_id.isin(keep)]
        keepv = set(sorted(val.beatmap_id.unique())[: max(8, args.limit_charts)])
        val = val[val.beatmap_id.isin(keepv)]
    log(f"host={os.uname().nodename} job={os.environ.get('SLURM_JOB_ID','')} "
        f"arm={args.arm} fit_rows={len(fit)} val_rows={len(val)} "
        f"fit_charts={fit.beatmap_id.nunique()} val_charts={val.beatmap_id.nunique()}")
    log(f"fit_tokens={fit.n_tokens.sum()/1e6:.3f}M val_tokens={val.n_tokens.sum()/1e6:.3f}M")

    train_ds = SegDataset(fit, spec, frame_hz, sigma_ms)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              collate_fn=collate, drop_last=False,
                              persistent_workers=args.num_workers > 0)
    if len(val):
        val_ds = SegDataset(val, spec, frame_hz, sigma_ms)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=max(1, args.num_workers // 2), pin_memory=True,
                                collate_fn=collate, drop_last=False)
    else:
        val_loader = []

    pm = ARMS[args.arm]
    model = FullChartModel(
        dim=pm["dim"], layers=pm["layers"], heads=pm["heads"],
        ff_mult=pm["ff_mult"], dropout=args.dropout,
        in_channels=spec.n_channels, conv_hidden=pm["conv_hidden"],
        max_frames=23000, local_layers=pm["local_layers"],
        window=128, global_tokens=pm["global_tokens"],
        global_feedback=pm["global_feedback"],
    ).to(device)
    counts = model.parameter_count()
    log(f"model={args.arm} mode={model.mode} params={counts}")

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr,
                            weight_decay=args.weight_decay, betas=(0.9, 0.98))
    ema = EMAState(teacher_params(model), enabled=True)
    start_epoch = 0
    gstep = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        if "ema" in ck:
            ema.load_state_dict(ck["ema"])
        start_epoch = int(ck.get("epoch", -1)) + 1
        gstep = int(ck.get("step", 0))
        log(f"resumed {args.resume} at epoch={start_epoch} step={gstep}")
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, args.grad_accum)))
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * args.warmup_frac))
    log(f"steps_per_epoch={steps_per_epoch} total_steps={total_steps} "
        f"warmup={warmup} lr={args.lr} batch={args.batch_size}x{args.grad_accum}")
    log(f"max_hours={args.max_hours} start={time.strftime('%F %T')}")

    (out / "config.json").write_text(json.dumps({"args": jsonable(vars(args)), "params": counts,
                                                 "steps_per_epoch": steps_per_epoch,
                                                 "total_steps": total_steps}, indent=2) + "\n")
    metrics = open(out / "metrics.jsonl", "a", encoding="utf-8")
    best = float("inf")
    patience = 0
    micro = 0
    t0 = time.time()
    running = 0.0
    running_n = 0
    tokens_seen = 0

    epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        for batch in train_loader:
            if args.limit_steps and micro >= args.limit_steps:
                break
            if time.time() - t0 > args.max_hours * 3600:
                log(f"max_hours reached at epoch={epoch} micro={micro}")
                break
            x = batch["x"].to(device, non_blocking=True)
            valid = batch["valid_len"].to(device)
            mt = int(batch["max_tokens"])
            m = make_mask(valid, mt, args.seed * 1000003 + micro,
                          args.mask_prob, args.mask_length, device)
            if not bool(m.any()):
                micro += 1
                continue
            bf16 = (not args.no_bf16) and device.type == "cuda"
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
                out_chart, _, _ = model.forward_student(x, valid, m)
                tlayers = model.forward_teacher(x, valid)
                target = model.target(tlayers, m, top_k=args.top_k)
                pred = model.predict(out_chart, m)
                loss = F.smooth_l1_loss(pred.float(), target.float(), beta=1.0)
            (loss / max(1, args.grad_accum)).backward()
            running += float(loss.detach())
            running_n += 1
            tokens_seen += int(valid.sum())
            micro += 1
            if micro % args.grad_accum == 0:
                lr = lr_at(gstep, total_steps, args.lr, warmup)
                for grp in opt.param_groups:
                    grp["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), args.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                decay = args.ema_start + (args.ema_end - args.ema_start) * min(
                    1.0, gstep / max(1, args.ema_anneal_steps))
                ema.update(teacher_params(model), student_ema_params(model), decay)
                gstep += 1
            if micro % args.log_every == 0:
                el = time.time() - t0
                tok_s = tokens_seen / max(1e-9, el)
                done_frac = gstep / max(1, total_steps)
                eta = el * (1.0 - done_frac) / max(1e-9, done_frac) if done_frac > 0 else float("nan")
                rec = {"epoch": epoch, "micro": micro, "step": gstep,
                       "loss": running / max(1, running_n),
                       "lr": float(opt.param_groups[0]["lr"]),
                       "tokens_s": tok_s, "elapsed_s": el,
                       "eta_s": eta, "mask_ratio": float(mask_ratio(m, valid)),
                       "target_var": float(target.float().std(dim=0).mean()),
                       "pred_var": float(pred.detach().float().std(dim=0).mean())}
                log(json.dumps(rec, sort_keys=True))
                metrics.write(json.dumps(rec, sort_keys=True) + "\n")
                metrics.flush()
                running = 0.0
                running_n = 0
        if args.limit_steps and micro >= args.limit_steps:
            break
        if len(val_loader) and not (args.limit_steps and micro < args.limit_steps):
            vm = validate(model, val_loader, device, args.val_limit_batches)
            log(f"VAL epoch={epoch} loss={vm:.6f}")
            rec = {"epoch": epoch, "step": gstep, "val_loss": vm,
                   "elapsed_s": time.time() - t0}
            metrics.write(json.dumps(rec, sort_keys=True) + "\n")
            metrics.flush()
            save_ckpt(out / "checkpoints" / "last.pt", model, opt, ema, gstep, epoch, args)
            save_ckpt(out / "checkpoints" / f"epoch{epoch:02d}.pt", model, opt, ema, gstep, epoch, args)
            if vm < best * 0.99:
                best = vm
                patience = 0
                save_ckpt(out / "checkpoints" / "best.pt", model, opt, ema, gstep, epoch, args)
            else:
                patience += 1
            if epoch + 1 >= 3 and patience >= 2:
                log(f"early stop epoch={epoch} best={best:.6f}")
                break
        elif epoch % max(1, args.save_every) == 0:
            save_ckpt(out / "checkpoints" / f"epoch{epoch:02d}.pt", model, opt, ema, gstep, epoch, args)

    save_ckpt(out / "checkpoints" / "last.pt", model, opt, ema, gstep, epoch, args)
    metrics.close()
    (out / "DONE").write_text(time.strftime("%F %T") + "\n")
    log(f"DONE arm={args.arm} steps={gstep} elapsed={time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
