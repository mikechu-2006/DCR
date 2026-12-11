"""From-scratch audio-style data2vec pretraining.

Usage (from data2vec_main/):
    python -m d2v_main.train --config configs/audio_style_base.yaml \
        --out-dir runs/base --ids-file splits/all_ids.txt

The code is single-process/single-GPU by design for the first run; DDP is a
straightforward extension (see README, "Not done yet").
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .charts import ChartStore
from .config import dump_config, load_config
from .data import ChartWindowDataset, PlannedWindowDataset, collate_windows
from .attributes import ChannelSpec
from .checkpoint import load_backbone_strict, load_model_state_expanded, save_backbone
from .masking import mask_ratio, span_mask
from .objectives import frame_valid_mask, pair_targets, recon_loss, zero_masked_frames
from .model import Data2VecModel, EMAState, cosine_lr
from .utils import git_rev, human_time, jsonl_append, repo_root, resolve_device, seed_all


def read_ids(path: str | Path) -> list[int]:
    ids = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                ids.append(int(line))
    return ids


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--osu-dir", default=None, help="override data.osu_dir")
    ap.add_argument("--ids-file", default=None, help="one beatmap_id per line; default all .osu")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke/debug)")
    ap.add_argument("--limit-charts", type=int, default=0, help="use only the first N charts")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None,
                    help="override train.save_every; 0 keeps only last.pt")
    ap.add_argument("--no-save-optimizer", action="store_true",
                    help="omit optimizer state from periodic step_*.pt checkpoints "
                         "(last.pt keeps it for resume)")
    ap.add_argument("--index-cache", default=None, help="path to chart_index JSON")
    ap.add_argument("--no-index-cache", action="store_true",
                    help="scan .osu files instead of using the persistent index")
    ap.add_argument("--init-from", default=None,
                    help="weights-only init (optionally expanding conv1); fresh schedule")
    ap.add_argument("--expand-channels", action="store_true",
                    help="zero-init new conv1 input columns when loading --init-from")
    ap.add_argument("--total-steps", type=int, default=0,
                    help="override LR-schedule horizon (default: steps_per_epoch * epochs)")
    ap.add_argument("--conv1-new-lr-mult", type=float, default=1.0,
                    help="gradient multiplier for conv1 columns beyond the first 8 (dead-channel escape)")
    ap.add_argument("--objective", choices=["data2vec", "recon"], default="data2vec",
                    help="pretraining objective (legacy default: data2vec)")
    ap.add_argument("--mask-before-conv", action="store_true",
                    help="zero the masked 100 Hz frames before the conv (paired RECON/D2V recipe)")
    ap.add_argument("--plan", default=None,
                    help="JSONL (epoch, step, chart_id, start, valid_len) window plan")
    ap.add_argument("--mask-seed", type=int, default=None,
                    help="mask RNG seed; default = --seed (paired arms share it)")
    ap.add_argument("--target-stats", default=None,
                    help="JSON per-channel {mean, std} used to normalise RECON targets")
    ap.add_argument("--init-backbone", default=None,
                    help="strict conv/student(+mask_emb) init shared by the paired arms")
    ap.add_argument("--export-backbone", default=None,
                    help="write a conv/student-only state dict to this path")
    return ap.parse_args(argv)


def build_loader(store, cfg, train: bool, batch_size: int, num_workers: int,
                 index_cache=None, use_index_cache: bool = True):
    ds = ChartWindowDataset(store, cfg, train=train, index_cache=index_cache,
                            use_index_cache=use_index_cache)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=train, num_workers=num_workers,
        collate_fn=collate_windows, drop_last=train, pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    ), ds



# ---------------------------------------------------------------------------
# Objective ablation path (RECON vs D2V), added 2026-12-06.
#
# Legacy main() above is untouched: this path is only taken when one of
# --objective recon / --mask-before-conv / --plan is given.
# ---------------------------------------------------------------------------

def read_plan(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"empty plan: {path}")
    return rows


def sha256_file(path: str | Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rng_state() -> dict:
    st = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _restore_rng(st: dict | None) -> None:
    if not st:
        return
    if st.get("cpu") is not None:
        torch.set_rng_state(st["cpu"])
    if st.get("cuda") and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(st["cuda"])
        except Exception:
            pass


def _save_obj_ckpt(path: Path, model, opt, ema, step: int, cfg: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "ema": ema.state_dict() if ema is not None else None,
                "step": int(step), "cfg": cfg, "rng": _rng_state(), **meta}, path)


def _recon_report(pred, tgt, w, spec) -> dict:
    p, g = pred.float(), tgt.float()
    ww = w.unsqueeze(-1)
    denom = ww.sum().clamp_min(1.0)
    out = {"mae": float(((p - g).abs() * ww).sum() / (denom * p.size(-1))),
           "to_mean": float((g.abs() * ww).sum() / (denom * p.size(-1)))}
    groups = [("base", slice(0, 8))] + [(gname, spec.slice_of(gname)) for gname in spec.groups]
    for name, sl in groups:
        n_ch = len(range(*sl.indices(p.size(-1))))
        num = ((p[:, :, sl] - g[:, :, sl]).abs() * ww).sum()
        out["mae_" + name] = float(num / (denom * max(1, n_ch)))
    act = g.abs() > 0.5
    out["mae_active"] = float((((p - g).abs() * act) * ww).sum()
                              / ((act * ww).sum().clamp_min(1.0)))
    out["frac_active"] = float((act * ww).sum() / (ww.expand_as(p).sum().clamp_min(1.0)))
    return out


def run_objective(args, cfg: dict) -> int:
    t = cfg["train"]
    seed = int(cfg["seed"])
    mask_seed = int(args.mask_seed if args.mask_seed is not None else seed)
    seed_all(seed)
    device = resolve_device(args.device or str(t.get("device", "auto")))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as fh:
        fh.write(dump_config(cfg))
    print(f"[run] objective={args.objective} mask_before_conv={bool(args.mask_before_conv)} "
          f"out={out_dir} device={device} git={git_rev(repo_root())}", flush=True)

    spec = ChannelSpec.from_config(cfg)
    ids = read_ids(args.ids_file) if args.ids_file else None
    store = ChartStore(cfg["data"]["osu_dir"], ids=ids)
    rows = read_plan(args.plan)
    batch_size = int(t["batch_size"])
    steps_per_epoch = len(rows) // batch_size
    total_steps = int(args.total_steps) if args.total_steps else steps_per_epoch
    stop_at = int(args.max_steps) if args.max_steps else total_steps
    warmup = max(1, int(total_steps * float(t["warmup_ratio"])))
    print(f"[plan] charts={len(store)} rows={len(rows)} steps={total_steps} "
          f"steps_per_epoch={steps_per_epoch} warmup={warmup}", flush=True)

    model = Data2VecModel(cfg, with_teacher=(args.objective == "data2vec"))
    if args.objective == "recon":
        model.enable_recon_head(2 * spec.n_channels)
        model.student_head.requires_grad_(False)
    if args.init_backbone:
        ck = torch.load(args.init_backbone, map_location="cpu", weights_only=False)
        info = load_backbone_strict(model, ck, with_mask_emb=True)
        print(f"[init] backbone from {args.init_backbone}: {info}", flush=True)
    model.to(device)
    mean = std = None
    if args.objective == "recon":
        if not args.target_stats:
            raise SystemExit("--objective recon requires --target-stats")
        stats = json.loads(Path(args.target_stats).read_text(encoding="utf-8"))
        mean = torch.tensor(stats["mean"], dtype=torch.float32, device=device)
        std = torch.tensor(stats["std"], dtype=torch.float32, device=device).clamp_min(0.1)
    ema = None
    if model.teacher is not None:
        ema = EMAState(model.teacher, enabled=bool(t.get("ema_fp32", True)))
    print(f"[model] {model.parameter_count()}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=float(t["lr"]), weight_decay=float(t["weight_decay"]),
                            betas=(0.9, 0.98))
    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if ema is not None and ck.get("ema"):
            ema.load_state_dict(ck["ema"])
        start_step = int(ck.get("step", 0))
        _restore_rng(ck.get("rng"))
        print(f"[run] resumed {args.resume} at step {start_step}", flush=True)
        if __import__("os").environ.get("A20D_DEBUG_RNG"):
            print("[dbg] rng after restore",
                  int(torch.get_rng_state().to(torch.int64).sum()), flush=True)

    ds = PlannedWindowDataset(store, cfg, rows)
    if start_step > 0:
        ds = torch.utils.data.Subset(ds, list(range(start_step * batch_size, len(ds))))
    # A dedicated generator for the loader iterator: otherwise DataLoader draws
    # the worker base seed from the global RNG, which would shift the dropout
    # stream on resume (the iterator is re-created after the state restore).
    loader_gen = torch.Generator().manual_seed(seed * 7717 + 11)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=True,
                        num_workers=int(t["num_workers"]), collate_fn=collate_windows,
                        pin_memory=torch.cuda.is_available(), generator=loader_gen,
                        persistent_workers=int(t["num_workers"]) > 0)
    print(f"[data] batches={len(loader)}", flush=True)

    meta = {"objective": args.objective, "mask_before_conv": bool(args.mask_before_conv),
            "mask_seed": mask_seed, "plan": str(args.plan),
            "plan_sha256": sha256_file(args.plan),
            "init_backbone": str(args.init_backbone) if args.init_backbone else None,
            "target_stats": str(args.target_stats) if args.target_stats else None}
    ema_start, ema_end = float(t["ema_start"]), float(t["ema_end"])
    ema_anneal = max(1, int(t["ema_anneal_steps"]))
    log_every, save_every = int(t["log_every"]), int(t["save_every"])
    amp = bool(t.get("amp", True)) and device.type == "cuda"
    p_span, l_span = float(cfg["model"]["mask_prob"]), int(cfg["model"]["mask_length"])

    model.train()
    step = start_step
    t0, running, running_n = time.time(), 0.0, 0
    bad = 0
    for batch in loader:
        if step >= stop_at:
            break
        x = batch["x"].to(device, non_blocking=True)
        valid_in = batch["valid_len"].to(device, non_blocking=True)
        b, _, t_in = x.shape
        t_out = (t_in + 1) // 2
        valid_out = (valid_in + 1) // 2
        valid_mask = torch.arange(t_out, device=device)[None, :] < valid_out[:, None]

        def draw_mask(offset: int):
            gen = torch.Generator().manual_seed(mask_seed * 1000003 + step + offset)
            m = span_mask(valid_out.cpu(), t_out, p_span, l_span, generator=gen).to(device)
            return m & valid_mask

        mask = draw_mask(0)
        tries = 0
        while not bool(mask.any()) and tries < 4:
            tries += 1
            mask = draw_mask(1000003 * tries)
        if not bool(mask.any()):
            bad += 1
            continue

        lr = cosine_lr(step, total_steps, float(t["lr"]), warmup)
        for group in opt.param_groups:
            group["lr"] = lr
        if __import__("os").environ.get("A20D_DEBUG_RNG"):
            print(f"[dbg] step={step} rng",
                  int(torch.get_rng_state().to(torch.int64).sum()),
                  "mask", int(mask.sum()), "charts", batch["chart_id"].tolist(),
                  "valid", valid_in.tolist(),
                  "xsum", float(x.sum()), "xabs", float(x.abs().sum()), flush=True)
        x_student = zero_masked_frames(x, mask) if args.mask_before_conv else x
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            out, layers = model.forward_student(x, valid_mask, mask, x_student=x_student)
            if args.objective == "data2vec":
                with torch.no_grad():
                    _, t_layers = model.forward_teacher(x, valid_mask)
                    target = model.target(t_layers, mask)
                pred = model.predict(out, mask)
                loss = F.smooth_l1_loss(pred.float(), target.float(),
                                        beta=model.loss_beta, reduction="mean")
            else:
                fv = frame_valid_mask(valid_in, t_in)
                tgt, w = pair_targets(x, mask, fv, mean, std)
                pred = model.predict_recon(out, mask, spec.n_channels)
                loss = recon_loss(pred, tgt, w, beta=model.loss_beta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], float(t["grad_clip"]))
        opt.step()
        if ema is not None:
            decay = ema_start + (ema_end - ema_start) * min(1.0, step / ema_anneal)
            ema.update(model.teacher, model.student, decay)
        running += float(loss.detach())
        running_n += 1
        if step % log_every == 0:
            with torch.no_grad():
                rec = {"step": step, "loss": running / max(1, running_n), "lr": lr,
                       "mask_ratio": float(mask_ratio(mask, valid_out)),
                       "sec": round(time.time() - t0, 1), "objective": args.objective}
                if args.objective == "data2vec":
                    rec["target_var"] = float(target.float().std(dim=0).mean())
                    rec["pred_var"] = float(pred.float().std(dim=0).mean())
                else:
                    rec.update(_recon_report(pred, tgt, w, spec))
            print(json.dumps(rec), flush=True)
            jsonl_append(out_dir / "metrics.jsonl", rec)
            running, running_n = 0.0, 0
        if save_every > 0 and step > 0 and step % save_every == 0:
            _save_obj_ckpt(out_dir / "checkpoints" / f"step_{step:07d}.pt",
                           model, opt, ema, step, cfg, meta)
        step += 1
    _save_obj_ckpt(out_dir / "checkpoints" / "last.pt", model, opt, ema, step, cfg, meta)
    if args.export_backbone:
        info = save_backbone(model, args.export_backbone,
                             extra={**meta, "step": step, "cfg": cfg})
        print(f"[export] backbone {info}", flush=True)
    elapsed = time.time() - t0
    metrics = {**meta, "steps": step, "bad_batches": bad,
               "elapsed_sec": round(elapsed, 1),
               "steps_per_sec": round(step / max(1e-6, elapsed), 3),
               "git_rev": git_rev(repo_root())}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1) + chr(10))
    print(f"[done] steps={step} elapsed={human_time(elapsed)} "
          f"steps_per_sec={metrics['steps_per_sec']} bad={bad}", flush=True)
    if device.type == "cuda":
        print(f"[mem] max_allocated_gb={torch.cuda.max_memory_allocated() / 1e9:.2f}", flush=True)
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.osu_dir:
        cfg["data"]["osu_dir"] = args.osu_dir
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        cfg["train"]["num_workers"] = args.num_workers
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.log_every is not None:
        cfg["train"]["log_every"] = args.log_every
    if args.save_every is not None:
        cfg["train"]["save_every"] = args.save_every
    t = cfg["train"]
    if args.objective != "data2vec" or args.mask_before_conv or args.plan:
        return run_objective(args, cfg)
    seed_all(int(cfg["seed"]))
    device = resolve_device(args.device or str(t.get("device", "auto")))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as fh:
        fh.write(dump_config(cfg))
    print(f"[run] out={out_dir} device={device} git={git_rev(repo_root())}", flush=True)

    ids = read_ids(args.ids_file) if args.ids_file else None
    if args.limit_charts:
        ids = (ids or ChartStore(cfg["data"]["osu_dir"]).ids)[: args.limit_charts]
    store = ChartStore(cfg["data"]["osu_dir"], ids=ids)
    print(f"[data] charts={len(store)}", flush=True)
    loader, ds = build_loader(store, cfg, True, int(t["batch_size"]), int(t["num_workers"]),
                              args.index_cache, not args.no_index_cache)
    print(f"[data] train windows/epoch={len(ds)} steps/epoch={len(loader)}", flush=True)

    spec = ChannelSpec.from_config(cfg)
    model = Data2VecModel(cfg).to(device)
    assert int(model.conv.conv1.in_channels) == spec.n_channels, (
        model.conv.conv1.in_channels, spec.n_channels)
    print(f"[model] channels={spec.n_channels} groups={spec.groups} "
          f"names={spec.names}", flush=True)
    if float(args.conv1_new_lr_mult) != 1.0:
        mult = float(args.conv1_new_lr_mult)
        base_in = 8

        def _scale_new_channels(grad):
            if grad.shape[1] > base_in:
                grad = grad.clone()
                grad[:, base_in:, :] *= mult
            return grad

        model.conv.conv1.weight.register_hook(_scale_new_channels)
        print(f"[model] conv1 new-channel grad multiplier={mult}", flush=True)
    if args.init_from:
        if args.resume:
            raise SystemExit("--init-from and --resume are mutually exclusive")
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        info = load_model_state_expanded(model, init_ckpt, expand=bool(args.expand_channels))
        print(f"[init] from {args.init_from}: {info}", flush=True)
    ema = EMAState(model.teacher, enabled=bool(t.get("ema_fp32", True)))
    print(f"[model] {model.parameter_count()} ema_fp32={ema.enabled}", flush=True)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(t["lr"]), weight_decay=float(t["weight_decay"]), betas=(0.9, 0.98),
    )
    steps_per_epoch = max(1, len(loader))
    total_steps = (int(args.total_steps) if args.total_steps
                   else steps_per_epoch * int(t["epochs"]))
    warmup = max(1, int(total_steps * float(t["warmup_ratio"])))
    print(f"[schedule] steps_per_epoch={steps_per_epoch} total_steps={total_steps} "
          f"warmup={warmup} init_from={args.init_from}", flush=True)
    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        ema.load_state_dict(ckpt.get("ema"))
        start_step = int(ckpt.get("step", 0))
        print(f"[run] resumed {args.resume} at step {start_step}", flush=True)
    ema_start = float(t["ema_start"])
    ema_end = float(t["ema_end"])
    ema_anneal = max(1, int(t["ema_anneal_steps"]))
    log_every = int(t["log_every"])
    save_every = int(t["save_every"])
    amp = bool(t.get("amp", True)) and device.type == "cuda"

    model.train()
    step = start_step
    t0 = time.time()
    running = 0.0
    running_n = 0
    for epoch in range(int(t["epochs"])):
        if args.max_steps and step >= args.max_steps:
            break
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            valid_in = batch["valid_len"].to(device, non_blocking=True)
            b, _, t_in = x.shape
            t_out = (t_in + 1) // 2
            valid_out = (valid_in + 1) // 2
            valid_mask = torch.arange(t_out, device=device)[None, :] < valid_out[:, None]
            gen = torch.Generator().manual_seed(int(cfg["seed"]) * 1000003 + step)
            mask = span_mask(valid_out.cpu(), t_out, float(cfg["model"]["mask_prob"]),
                             int(cfg["model"]["mask_length"]), generator=gen).to(device)
            mask = mask & valid_mask
            if not bool(mask.any()):
                continue
            lr = cosine_lr(step, total_steps, float(t["lr"]), warmup)
            for group in opt.param_groups:
                group["lr"] = lr
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                out, layers = model.forward_student(x, valid_mask, mask)
                with torch.no_grad():
                    _, t_layers = model.forward_teacher(x, valid_mask)
                    target = model.target(t_layers, mask)
                pred = model.predict(out, mask)
                loss = F.smooth_l1_loss(pred, target, beta=model.loss_beta, reduction="mean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], float(t["grad_clip"]))
            opt.step()
            decay = ema_start + (ema_end - ema_start) * min(1.0, step / ema_anneal)
            ema.update(model.teacher, model.student, decay)
            running += float(loss.detach())
            running_n += 1
            if step % log_every == 0:
                with torch.no_grad():
                    tv = float(target.float().std(dim=0).mean())
                    pv = float(pred.float().std(dim=0).mean())
                    mr = float(mask_ratio(mask, valid_out))
                chan_health = {}
                if spec.n_channels > 8:
                    w1 = model.conv.conv1.weight.detach().float()
                    for g in spec.groups:
                        if g == "base":
                            continue
                        sl = spec.slice_of(g)
                        chan_health["w_" + g] = round(float(w1[:, sl, :].abs().mean()), 6)
                rec = {
                    "step": step, "epoch": epoch, "loss": running / max(1, running_n),
                    "lr": lr, "ema": decay, "mask_ratio": mr,
                    "target_var": tv, "pred_var": pv,
                    "elapsed": round(time.time() - t0, 1),
                    **chan_health,
                }
                print(json.dumps(rec), flush=True)
                jsonl_append(out_dir / "metrics.jsonl", rec)
                running = 0.0
                running_n = 0
            if save_every > 0 and step > 0 and step % save_every == 0:
                save_ckpt(out_dir / "checkpoints" / f"step_{step:07d}.pt", model, opt, ema,
                          step, cfg, save_optimizer=not args.no_save_optimizer)
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
    save_ckpt(out_dir / "checkpoints" / "last.pt", model, opt, ema, step, cfg)
    elapsed = time.time() - t0
    print(f"[done] steps={step} elapsed={human_time(elapsed)} "
          f"steps_per_sec={step / max(1e-6, elapsed):.3f}", flush=True)
    if device.type == "cuda":
        print(f"[mem] max_allocated_gb={torch.cuda.max_memory_allocated() / 1e9:.2f}", flush=True)
    return 0


def save_ckpt(path: Path, model, opt, ema, step: int, cfg: dict,
              save_optimizer: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(),
                "optimizer": opt.state_dict() if save_optimizer else None,
                "ema": ema.state_dict(), "step": step, "cfg": cfg}, path)


if __name__ == "__main__":
    sys.exit(main())