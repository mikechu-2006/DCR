#!/usr/bin/env python3
"""Paired data2vec pretraining for the S512-L attention-radius experiment.

Same recipe as scripts/pretrain_full_chart.py (mask_prob 0.065, mask_length 10,
teacher top-6 target, EMA, AdamW, bf16, batch 2 x grad-accum 2) with three
additions needed by the paired experiment:

  * --upper-window: radius of blocks >= local_layers (128 control / 512 wide);
  * deterministic init/data/mask seeds so both arms see identical batches;
  * paired early stopping.  Each arm computes its own would-stop epoch from the
    fixed-mask SSL val loss, writes status.json, and keeps training until the
    later of the two stop epochs (capped at --epochs).  The comparison epoch is
    therefore the same for both arms.

The student and the EMA teacher share the same per-layer radii (through
FullChartModel.upper_window).  Checkpoints store upper_window in args.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import random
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
from d2v_main.masking import span_mask  # noqa: E402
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

VAL_MASK_SEED = 12345
N_BATCH_HASH = 100


def log(msg: str) -> None:
    print(f"[radius-pretrain] {msg}", flush=True)


def jsonable(d):
    out = {}
    for k, v in d.items():
        out[k] = str(v) if isinstance(v, Path) else v
    return out


def state_hash(model: FullChartModel) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd):
        v = sd[k]
        h.update(k.encode())
        h.update(np.ascontiguousarray(v.detach().float().cpu().numpy()).tobytes())
    return h.hexdigest()


class SegDataset(Dataset):
    """Plan rows -> (C, frames) rolls with one chart cache per playback rate.

    rate_pct == 100 reads the original data/osu_cache .osu, so the original-speed
    path is bit-identical to the historical runs.  Other rates read the
    pre-materialised data/osu_rate/<rate_pct>/<beatmap_id>.osu produced by
    scripts/materialize_rate_osu.py; segment frames come from the plan file and
    are only clamped to the transformed chart's n_frames.
    """

    def __init__(self, rows: pd.DataFrame, spec: ChannelSpec, frame_hz: int,
                 sigma_ms: float, rate_osu_dir: Path | None = None,
                 max_entries: int = 1024):
        self.rows = rows.reset_index(drop=True)
        if "rate_pct" not in self.rows.columns:
            self.rows["rate_pct"] = 100
        self.rate_pct = self.rows.rate_pct.astype(int).to_numpy()
        self.frame_hz = int(frame_hz)
        self.sigma_ms = float(sigma_ms)
        self.spec = spec
        self.max_entries = int(max_entries)
        self.rate_osu_dir = None if rate_osu_dir is None else Path(rate_osu_dir)
        ids = sorted(int(x) for x in self.rows.beatmap_id.unique())
        self.store = ChartStore(ROOT / "data/osu_cache", ids=ids)
        self._caches: dict[int, ChartCache] = {}

    def _cache(self, rate_pct: int) -> ChartCache:
        rate_pct = int(rate_pct)
        hit = self._caches.get(rate_pct)
        if hit is not None:
            return hit
        if rate_pct == 100:
            store = self.store
        else:
            if self.rate_osu_dir is None:
                raise RuntimeError(f"rate_pct={rate_pct} needs --rate-osu-dir")
            ids = sorted({int(b) for b, r in zip(self.rows.beatmap_id, self.rate_pct)
                          if int(r) == rate_pct})
            store = ChartStore(self.rate_osu_dir / str(rate_pct), ids=ids)
            missing = [i for i in ids if i not in store.paths]
            if missing:
                raise RuntimeError(
                    f"rate_pct={rate_pct}: {len(missing)} charts missing under "
                    f"{self.rate_osu_dir / str(rate_pct)} (first={missing[:5]}); "
                    "run scripts/materialize_rate_osu.py")
        cache = ChartCache(store, self.frame_hz, 800, self.sigma_ms, 100,
                           spec=self.spec, max_entries=self.max_entries)
        self._caches[rate_pct] = cache
        return cache

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        bid = int(r.beatmap_id)
        rate = int(self.rate_pct[i])
        x = build_roll(self._cache(rate), bid,
                       int(r.start_frame), int(r.end_frame))
        if x is None:
            raise RuntimeError(f"empty roll for {bid} rate={rate}")
        frames = int(x.shape[1])
        return {
            "x": torch.from_numpy(x),
            "valid_len": int((frames + 1) // 2),
            "bid": bid,
            "seg": int(r.segment_idx),
        }


def collate(batch, pad_multiple: int = 1):
    max_frames = max(int(b["x"].shape[1]) for b in batch)
    max_tokens = (max_frames + 1) // 2
    if int(pad_multiple) > 1:
        # Rounding the padded length keeps the number of distinct compiled shapes
        # small (flex attention re-specialises per shape); padding tokens are
        # excluded from the loss by valid_len, so this does not change the data.
        max_tokens = int(math.ceil(max_tokens / int(pad_multiple))) * int(pad_multiple)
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


class PlanBatchSampler:
    """Fixed per-epoch order, resumable from a segment offset.

    The epoch order is one randperm draw (seed*1000 + plan_epoch + 1), so the same
    plan and seed give the same batch order in every arm, and a run killed
    mid-epoch can resume at the first unconsumed segment instead of replaying the
    whole epoch.
    """

    def __init__(self, order: list[int], batch_size: int, start: int = 0):
        self.order = list(order)
        self.batch_size = int(batch_size)
        self.start = max(0, int(start))

    def __iter__(self):
        for i in range(self.start, len(self.order), self.batch_size):
            yield self.order[i:i + self.batch_size]

    def __len__(self):
        return math.ceil(max(0, len(self.order) - self.start) / self.batch_size)


def epoch_order(n: int, seed: int, ekey: int) -> list[int]:
    gen = torch.Generator()
    gen.manual_seed(int(seed) * 1000 + int(ekey) + 1)
    return torch.randperm(int(n), generator=gen).tolist()


def mem_available_gib() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    except Exception:
        pass
    return -1.0


def self_rss_gib() -> float:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    except Exception:
        pass
    return -1.0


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


@torch.no_grad()
def validate(model, loader, device, max_steps: int = 0) -> dict:
    """Fixed-mask SSL val loss normalised by the number of masked positions."""
    model.eval()
    total = 0.0
    seen = 0
    tstd = 0.0
    pstd = 0.0
    nb = 0
    for bi, batch in enumerate(loader):
        if max_steps and bi >= max_steps:
            break
        x = batch["x"].to(device, non_blocking=True)
        valid = batch["valid_len"].to(device)
        mt = int(batch["max_tokens"])
        m = make_mask(valid, mt, VAL_MASK_SEED + bi, 0.065, 10, device)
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
        # loss is a sum over (masked token, dim); normalise to a per-element mean
        total += float(loss) / float(target.shape[-1])
        seen += n
        tstd += float(target.float().std(dim=0).mean()) * n
        pstd += float(pred.detach().float().std(dim=0).mean()) * n
        nb += n
    model.train()
    return {"loss": total / max(1, seen),
            "masked_tokens": int(seen),
            "target_std": tstd / max(1, nb),
            "pred_std": pstd / max(1, nb)}


def save_ckpt(path: Path, model, opt, ema, step: int, epoch: int, args,
              epoch_micro: int = -1, micro: int = 0, tokens_seen: int = 0,
              pad_tokens: int = 0):
    """Write the checkpoint atomically so an OOM kill cannot leave a torn file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "ema": ema.state_dict(), "step": int(step), "epoch": int(epoch),
                "epoch_micro": int(epoch_micro), "micro": int(micro),
                "tokens_seen": int(tokens_seen), "pad_tokens": int(pad_tokens),
                "args": vars(args), "cfg": vars(args)}, tmp)
    os.replace(tmp, path)


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def read_json_safe(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--upper-window", type=int, default=128)
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--val-manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet",
                    help="source of pretrain_split=val rows when --manifest is an "
                         "extended-epoch plan without val rows")
    ap.add_argument("--rate-osu-dir", type=Path, default=ROOT / "data/osu_rate",
                    help="root of the materialised rate-shifted .osu corpus")
    ap.add_argument("--max-frames", type=int, default=23000,
                    help="token capacity of the sinusoidal position table; a 420 s "
                         "segment at 0.9x reaches 23,334 tokens")
    ap.add_argument("--cache-entries", type=int, default=1024,
                    help="FIFO bound per per-rate chart cache (0 = unbounded)")
    ap.add_argument("--ckpt-every-steps", type=int, default=500,
                    help="write a resumable partial.pt every N optimizer steps (0 = off)")
    ap.add_argument("--min-avail-gib", type=float, default=1.5,
                    help="checkpoint and pause when MemAvailable drops below this")
    ap.add_argument("--pad-multiple", type=int, default=1,
                    help="round each batch's padded token length up to this multiple "
                         "(fewer distinct compiled shapes); 1 disables")
    ap.add_argument("--config", type=Path,
                    default=ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--schedule-epochs", type=int, default=0,
                    help="LR schedule horizon in epochs (default: --epochs)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=8)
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
    ap.add_argument("--max-hours", type=float, default=9.0)
    ap.add_argument("--init-ckpt", type=Path, default=None,
                    help="model state dict to load before training")
    ap.add_argument("--early-stop-patience", type=int, default=2)
    ap.add_argument("--min-epochs", type=int, default=3)
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--peer-status-dir", type=Path, default=None,
                    help="other arm's out-dir; pace-sync early stopping across arms")
    ap.add_argument("--peer-wait-minutes", type=float, default=90.0)
    ap.add_argument("--peer-catchup-minutes", type=float, default=45.0,
                    help="once this arm stops early, wait this long for the peer to reach "
                         "the same epoch so both stay in lockstep")
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--limit-ids", type=str, default="",
                    help="comma-separated beatmap_ids to keep (smoke tests)")
    ap.add_argument("--limit-steps", type=int, default=0)
    ap.add_argument("--smoke-forward", action="store_true",
                    help="CPU smoke: forward/val/checkpoint plumbing without backward")
    ap.add_argument("--val-limit-batches", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-bf16", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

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
    has_plan = "epoch" in manifest.columns
    if has_plan:
        plan_epochs = [int(e) for e in sorted(manifest.epoch.unique())]
        base = pd.read_parquet(args.val_manifest)
        val = base[base.pretrain_split == "val"].copy()
    else:
        plan_epochs = list(range(args.epochs))
        val = manifest[manifest.pretrain_split == "val"].copy()
    if has_plan:
        epoch_rows = {e: manifest[manifest.epoch == e].reset_index(drop=True)
                      for e in plan_epochs}
    else:
        fit = manifest[manifest.pretrain_split == "fit"].reset_index(drop=True)
        epoch_rows = {e: fit for e in plan_epochs}
    if args.limit_ids:
        keep = {int(x) for x in args.limit_ids.split(",") if x.strip()}
        epoch_rows = {e: r[r.beatmap_id.isin(keep)].reset_index(drop=True)
                      for e, r in epoch_rows.items()}
        val = val[val.beatmap_id.isin(keep)]
    if args.limit_charts:
        keep = set(sorted(manifest.beatmap_id.unique())[: args.limit_charts])
        epoch_rows = {e: r[r.beatmap_id.isin(keep)].reset_index(drop=True)
                      for e, r in epoch_rows.items()}
        keepv = set(sorted(val.beatmap_id.unique())[: max(8, args.limit_charts)])
        val = val[val.beatmap_id.isin(keepv)]
    log(f"host={os.uname().nodename} job={os.environ.get('SLURM_JOB_ID','')} "
        f"arm={args.arm} upper_window={args.upper_window} plan={has_plan} "
        f"plan_epochs={plan_epochs} val_rows={len(val)} "
        f"val_charts={val.beatmap_id.nunique()}")
    for e in plan_epochs:
        rows = epoch_rows[e]
        rates = (rows.rate_pct.value_counts().to_dict()
                 if "rate_pct" in rows.columns else {100: len(rows)})
        log(f"plan_epoch={e} rows={len(rows)} "
            f"charts={rows.beatmap_id.nunique()} "
            f"tokens={rows.n_tokens.sum()/1e6:.3f}M rates={dict(sorted(rates.items()))}")
    log(f"val_tokens={val.n_tokens.sum()/1e6:.3f}M")

    val_loader = []
    if len(val):
        val_ds = SegDataset(val, spec, frame_hz, sigma_ms)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=max(1, args.num_workers // 2),
                                pin_memory=True, collate_fn=collate, drop_last=False)

    pm = ARMS[args.arm]
    model = FullChartModel(
        dim=pm["dim"], layers=pm["layers"], heads=pm["heads"],
        ff_mult=pm["ff_mult"], dropout=args.dropout,
        in_channels=spec.n_channels, conv_hidden=pm["conv_hidden"],
        max_frames=int(args.max_frames), local_layers=pm["local_layers"],
        window=128, upper_window=args.upper_window,
        global_tokens=pm["global_tokens"],
        global_feedback=pm["global_feedback"],
    ).to(device)
    init_hash = state_hash(model)
    if args.init_ckpt is not None:
        init = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        state = init["model"] if isinstance(init, dict) and "model" in init else init
        missing, unexpected = model.load_state_dict(state, strict=True)
        log(f"loaded init ckpt {args.init_ckpt} hash_now={state_hash(model)}")
        if init_hash != state_hash(model):
            init_hash = state_hash(model)
    counts = model.parameter_count()
    log(f"model={args.arm} mode={model.mode} params={counts} init_hash={init_hash}")

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr,
                            weight_decay=args.weight_decay, betas=(0.9, 0.98))
    ema = EMAState(teacher_params(model), enabled=True)
    start_epoch = 0
    start_micro = 0
    gstep = 0
    resume_micro = 0
    resume_tokens = 0
    resume_pad = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        if "ema" in ck:
            ema.load_state_dict(ck["ema"])
        start_epoch = int(ck.get("epoch", -1))
        start_micro = int(ck.get("epoch_micro", -1))
        if start_micro < 0:          # epoch-boundary checkpoint: start the next epoch
            start_epoch += 1
            start_micro = 0
        gstep = int(ck.get("step", 0))
        resume_micro = int(ck.get("micro", 0))
        resume_tokens = int(ck.get("tokens_seen", 0))
        resume_pad = int(ck.get("pad_tokens", 0))
        log(f"resumed {args.resume} at epoch={start_epoch} "
            f"epoch_micro={start_micro} step={gstep} "
            f"tokens_seen={resume_tokens}")

    steps_per_epoch = {
        e: max(1, math.ceil(math.ceil(len(rows) / args.batch_size)
                            / max(1, args.grad_accum)))
        for e, rows in epoch_rows.items()}
    schedule_epochs = args.schedule_epochs or len(plan_epochs)
    total_planned = sum(steps_per_epoch.values())
    total_steps = int(round(total_planned * schedule_epochs / max(1, len(plan_epochs))))
    warmup = max(1, int(total_steps * args.warmup_frac))
    log(f"steps_per_epoch={steps_per_epoch} total_steps={total_steps} "
        f"warmup={warmup} lr={args.lr} batch={args.batch_size}x{args.grad_accum}")
    log(f"max_hours={args.max_hours} start={time.strftime('%F %T')}")

    write_json_atomic(out / "config.json", {
        "args": jsonable(vars(args)), "params": counts,
        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
        "schedule_epochs": schedule_epochs, "plan_epochs": plan_epochs,
        "init_hash": init_hash})
    metrics = open(out / "metrics.jsonl", "a", encoding="utf-8")
    status_path = out / "status.json"
    peer_status_path = (args.peer_status_dir / "status.json"
                        if args.peer_status_dir is not None else None)
    best = float("inf")
    best_epoch = -1
    patience = 0
    stop_epoch = None
    val_curve = []
    micro = resume_micro
    tok0 = resume_tokens
    gstep0 = gstep
    t0 = time.time()
    running = 0.0
    running_n = 0
    tokens_seen = resume_tokens
    pad_tokens = resume_pad
    batch_hashes = []
    last_epoch = start_epoch - 1

    for epoch in range(start_epoch, len(plan_epochs)):
        ekey = int(plan_epochs[epoch])
        rows = epoch_rows[ekey]
        skip = (start_micro * args.batch_size) if epoch == start_epoch else 0
        sampler = PlanBatchSampler(epoch_order(len(rows), args.seed, ekey),
                                   args.batch_size, start=skip)
        epoch_micro = skip // args.batch_size
        train_ds = SegDataset(rows, spec, frame_hz, sigma_ms,
                              rate_osu_dir=args.rate_osu_dir,
                              max_entries=args.cache_entries)
        train_loader = DataLoader(train_ds, batch_sampler=sampler,
                                  num_workers=args.num_workers, pin_memory=True,
                                  collate_fn=functools.partial(
                                      collate, pad_multiple=args.pad_multiple),
                                  persistent_workers=False)
        log(f"epoch_start plan_epoch={ekey} rows={len(rows)} "
            f"steps={steps_per_epoch[ekey]} step_offset={gstep} "
            f"skip_segments={skip} mem_avail_gib={mem_available_gib():.1f}")
        last_epoch = epoch
        model.train()
        opt.zero_grad(set_to_none=True)
        for batch in train_loader:
            if args.limit_steps and micro >= args.limit_steps:
                break
            if time.time() - t0 > args.max_hours * 3600:
                log(f"max_hours reached at epoch={epoch} micro={micro}")
                break
            if args.min_avail_gib > 0 and epoch_micro % 10 == 0:
                avail = mem_available_gib()
                if 0.0 <= avail < args.min_avail_gib:
                    save_ckpt(out / "checkpoints" / "partial.pt", model, opt, ema,
                              gstep, epoch, args, epoch_micro=epoch_micro,
                              micro=micro, tokens_seen=tokens_seen,
                              pad_tokens=pad_tokens)
                    log(f"PAUSE_FOR_MEMORY avail_gib={avail:.2f} epoch={epoch} "
                        f"epoch_micro={epoch_micro} step={gstep}")
                    metrics.close()
                    return 3
            x = batch["x"].to(device, non_blocking=True)
            valid = batch["valid_len"].to(device)
            mt = int(batch["max_tokens"])
            pad_tokens += int(mt) * int(x.size(0)) - int(valid.sum())
            m = make_mask(valid, mt, args.seed * 1000003 + micro,
                          args.mask_prob, args.mask_length, device)
            if not bool(m.any()):
                micro += 1
                epoch_micro += 1
                continue
            if len(batch_hashes) < N_BATCH_HASH:
                hh = hashlib.sha1()
                hh.update(batch["bid"].numpy().astype(np.int64).tobytes())
                hh.update(batch["seg"].numpy().astype(np.int64).tobytes())
                hh.update(batch["valid_len"].numpy().astype(np.int64).tobytes())
                batch_hashes.append(hh.hexdigest())
                if len(batch_hashes) == N_BATCH_HASH:
                    write_json_atomic(out / "batch_hash.json",
                                      {"n": N_BATCH_HASH, "hashes": batch_hashes})
            bf16 = (not args.no_bf16) and device.type == "cuda"
            if args.smoke_forward:
                with torch.no_grad():
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
                        out_chart, _, _ = model.forward_student(x, valid, m)
                        tlayers = model.forward_teacher(x, valid)
                        target = model.target(tlayers, m, top_k=args.top_k)
                        pred = model.predict(out_chart, m)
                        loss = F.smooth_l1_loss(pred.float(), target.float(), beta=1.0)
                micro += 1
                epoch_micro += 1
                if micro >= 2:
                    break
                continue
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
            epoch_micro += 1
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
                if (args.ckpt_every_steps
                        and gstep % args.ckpt_every_steps == 0):
                    save_ckpt(out / "checkpoints" / "partial.pt", model, opt, ema,
                              gstep, epoch, args, epoch_micro=epoch_micro,
                              micro=micro, tokens_seen=tokens_seen,
                              pad_tokens=pad_tokens)
            if micro % args.log_every == 0:
                el = time.time() - t0
                # both rates are per-process so a resumed run reports the rate of
                # this attempt, not tokens accumulated before the restart
                tok_s = (tokens_seen - tok0) / max(1e-9, el)
                steps_done = max(1, gstep - gstep0)
                eta = el * max(0, total_steps - gstep) / steps_done
                rec = {"epoch": epoch, "micro": micro, "step": gstep,
                       "loss": running / max(1, running_n),
                       "lr": float(opt.param_groups[0]["lr"]),
                       "tokens_s": tok_s, "elapsed_s": el,
                       "valid_tokens": int(tokens_seen),
                       "pad_tokens": int(pad_tokens),
                       "mem_avail_gib": round(mem_available_gib(), 2),
                       "rss_gib": round(self_rss_gib(), 2),
                       "eta_s": eta, "mask_ratio": float(mask_ratio_safe(m, valid)),
                       "target_var": float(target.float().std(dim=0).mean()),
                       "pred_var": float(pred.detach().float().std(dim=0).mean())}
                log(json.dumps(rec, sort_keys=True))
                metrics.write(json.dumps(rec, sort_keys=True) + "\n")
                metrics.flush()
                running = 0.0
                running_n = 0
        if args.limit_steps and micro >= args.limit_steps:
            break

        vm = {"loss": float("nan"), "target_std": float("nan"), "pred_std": float("nan")}
        if val_loader:
            vm = validate(model, val_loader, device, args.val_limit_batches)
        rec = {"epoch": epoch, "step": gstep, "val_loss": vm["loss"],
               "val_target_std": vm["target_std"], "val_pred_std": vm["pred_std"],
               "elapsed_s": time.time() - t0}
        metrics.write(json.dumps(rec, sort_keys=True) + "\n")
        metrics.flush()
        log(f"VAL epoch={epoch} loss={vm['loss']:.6f} "
            f"target_std={vm['target_std']:.5f} pred_std={vm['pred_std']:.5f}")
        val_curve.append(rec)

        improved = vm["loss"] < best - 1e-8
        if improved:
            best = vm["loss"]
            best_epoch = epoch
            patience = 0
        else:
            patience += 1
        would_stop = (not args.no_early_stop and epoch + 1 >= args.min_epochs
                      and patience >= args.early_stop_patience)
        if would_stop and stop_epoch is None:
            stop_epoch = epoch
        if not args.no_early_stop and epoch + 1 >= len(plan_epochs) and stop_epoch is None:
            stop_epoch = epoch  # cap acts as the stop epoch

        ck_kw = dict(micro=micro, tokens_seen=tokens_seen, pad_tokens=pad_tokens)
        save_ckpt(out / "checkpoints" / "last.pt", model, opt, ema, gstep, epoch,
                  args, **ck_kw)
        if epoch % max(1, args.save_every) == 0:
            save_ckpt(out / "checkpoints" / f"epoch{epoch:02d}.pt",
                      model, opt, ema, gstep, epoch, args, **ck_kw)
        if improved:
            save_ckpt(out / "checkpoints" / "best.pt", model, opt, ema, gstep,
                      epoch, args, **ck_kw)
        write_json_atomic(status_path, {
            "role": str(out), "upper_window": int(args.upper_window),
            "epoch": int(epoch), "last_epoch": int(last_epoch),
            "stop_epoch": None if stop_epoch is None else int(stop_epoch),
            "best_epoch": int(best_epoch), "best_val": float(best),
            "elapsed_s": time.time() - t0})

        # ---------------------------------------------------------- pace sync
        if peer_status_path is not None:
            target_last = None
            peer = read_json_safe(peer_status_path)
            if would_stop or stop_epoch is not None:
                # Wait for the peer to reach the same epoch.  When one arm starts
                # first it stays in lockstep here instead of racing ahead to the
                # epoch cap; if the peer is dead this falls back after the wait.
                deadline = time.time() + args.peer_catchup_minutes * 60
                while time.time() < deadline:
                    peer = read_json_safe(peer_status_path)
                    if peer is not None and int(peer.get("epoch", -1)) >= epoch:
                        break
                    time.sleep(5)
            if peer is not None and int(peer.get("epoch", -1)) >= epoch:
                peer_stop = peer.get("stop_epoch")
                if stop_epoch is not None and peer_stop is not None:
                    target_last = min(len(plan_epochs) - 1, max(stop_epoch, int(peer_stop)))
            elif peer is None and (time.time() - t0) > args.peer_wait_minutes * 60:
                log(f"peer status missing for {args.peer_wait_minutes} min; "
                    f"falling back to own early stop")
                if would_stop:
                    target_last = epoch
            if target_last is not None and epoch >= target_last:
                log(f"PAIR STOP epoch={epoch} own_stop={stop_epoch} "
                    f"peer_stop={peer.get('stop_epoch') if peer else None}")
                break
        else:
            if would_stop:
                log(f"EARLY STOP epoch={epoch} best_epoch={best_epoch} "
                    f"best={best:.6f}")
                break

    epochs_run = last_epoch + 1
    save_ckpt(out / "checkpoints" / "last.pt", model, opt, ema, gstep, last_epoch, args)
    metrics.close()
    summary = {
        "arm": args.arm, "upper_window": int(args.upper_window),
        "seed": int(args.seed), "init_hash": init_hash,
        "steps": int(gstep), "tokens_seen": int(tokens_seen),
        "pad_tokens": int(pad_tokens),
        "valid_token_ratio": float(tokens_seen / max(1, tokens_seen + pad_tokens)),
        "epochs_run": int(epochs_run), "last_epoch": int(last_epoch),
        "best_epoch": int(best_epoch), "best_val": float(best),
        "stop_epoch": None if stop_epoch is None else int(stop_epoch),
        "val_curve": val_curve,
        "batch_hashes": batch_hashes,
        "elapsed_s": round(time.time() - t0, 1),
        "args": jsonable(vars(args)),
    }
    write_json_atomic(out / "summary.json", summary)
    (out / "DONE").write_text(time.strftime("%F %T") + "\n")
    log(f"DONE arm={args.arm} epochs={epochs_run} best_epoch={best_epoch} "
        f"stop_epoch={stop_epoch} steps={gstep} elapsed={time.time()-t0:.1f}s")
    return 0


def mask_ratio_safe(m, valid):
    try:
        from d2v_main.masking import mask_ratio
        return float(mask_ratio(m, valid))
    except Exception:
        return float("nan")


if __name__ == "__main__":
    raise SystemExit(main())
