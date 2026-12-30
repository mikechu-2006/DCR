"""Train the single 900k Beat Saber run, with exact chart-level phase jitter."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.beatsaber_njs192 import BeatSaberNJS192
from dcr.beatsaber_phase import PhaseCharts
from scripts.beatsaber_njs_train import (
    ROOT,
    SOURCES as BASE_SOURCES,
    atomic,
    digest,
    pair_loss,
    read_plan,
    verify,
    write_json,
)

MODEL = "H60-NJS-both-stem192-phase"
SOURCES = BASE_SOURCES + (
    "dcr/beatsaber_njs192.py",
    "dcr/beatsaber_phase.py",
    "dcr/beatsaber_charts.py",
    "scripts/beatsaber_njs192_train.py",
)
POINTS = [
    2000,
    10000,
    30000,
    60000,
    100000,
    150000,
    200000,
    250000,
    300000,
    400000,
    500000,
    600000,
    700000,
    800000,
    900000,
]
SCALE_AFTER = 100000
LR_WARMUP = 9000
MANIFEST = "8a2a84d69f2eef351ca8357bc7397eea0dda0572eba1e17f02e080c5c328c677"


def learning_rate(peak, seen, total):
    return (
        peak
        * min(1.0, seen / LR_WARMUP)
        * (0.55 + 0.45 * math.cos(math.pi * seen / total))
    )


def train_seed(args, meta, charts, seed):
    device = charts.device
    folder = args.out / f"seed{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    i, j, y = read_plan(args.data, meta, seed)
    total = len(i)
    warm = SCALE_AFTER
    steps = POINTS
    if total != steps[-1] or seed != 0:
        raise ValueError("Expected the complete seed 0 schedule")
    val = np.arange(meta["n_train"], len(charts.length))
    if len(val) != meta["n_val"]:
        raise ValueError("Unexpected number of charts")
    torch.manual_seed(seed)
    model = BeatSaberNJS192().to(device)
    log_beta = torch.nn.Parameter(torch.zeros((), device=device))
    params = list(model.parameters()) + [log_beta]
    opt = torch.optim.AdamW(
        [
            dict(params=[p for p in params if p.ndim > 1], weight_decay=0.01),
            dict(params=[p for p in params if p.ndim <= 1], weight_decay=0),
        ],
        lr=args.lr,
    )
    cfg = dict(
        model=MODEL,
        seed=seed,
        draws=total,
        batch=args.batch,
        frames=args.frames,
        lr=args.lr,
        threshold=0.4,
        add_scale_after=warm,
        milestones=steps,
        stem=[192, 192, 96],
        lr_warmup=LR_WARMUP,
        phase_ms=20,
        model_parameters=sum(p.numel() for p in model.parameters()),
        manifest_sha256=digest(args.data / "manifest.json"),
        sources={name: digest(ROOT / name) for name in SOURCES},
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        njs_mean=meta["njs_mean"],
        njs_std=meta["njs_std"],
    )
    config = folder / "config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError(f"Different run already present in {folder}")
    write_json(config, cfg)
    latest = folder / "latest.pt"
    seen = 0
    elapsed = 0.0
    if latest.exists():
        z = torch.load(latest, weights_only=True, map_location="cpu")
        if z["config"] != cfg:
            raise ValueError("Mismatched checkpoint")
        seen, elapsed = z["seen"], z["elapsed"]
        model.load_state_dict(z["model"])
        with torch.no_grad():
            log_beta.copy_(z["log_beta"])
        opt.load_state_dict(z["optimizer"])
        del z
        # The chart offset is keyed by seed, completed update count and chart index.
        for t in steps:
            if t <= seen and not (folder / f"val_{t}.npz").exists():
                raise ValueError(f"Missing validation for saved point {t}")
    elif any(folder.glob("val_*.npz")):
        raise ValueError("Missing resume checkpoint in a nonempty run")
    if seen == total and (folder / "done.json").is_file():
        print(f"seed {seed} already complete", flush=True)
        return
    print(
        f"start seed={seed} seen={seen} device={cfg['device']} torch={cfg['torch']}",
        flush=True,
    )
    start = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def log(event, **kwargs):
        row = dict(
            seed=seed,
            seen=seen,
            event=event,
            seconds=round(elapsed + time.monotonic() - start, 3),
            **kwargs,
        )
        line = json.dumps(row, allow_nan=False)
        with (folder / "metrics.jsonl").open("a") as f:
            print(line, file=f)
        print(line, flush=True)

    def save():
        state = dict(
            config=cfg,
            seen=seen,
            elapsed=elapsed + time.monotonic() - start,
            model=model.state_dict(),
            log_beta=log_beta.detach(),
            optimizer=opt.state_dict(),
        )
        atomic(latest, lambda f: torch.save(state, f))
        if seen in steps:
            snapshot = folder / f"state_{seen}.pt"
            # latest.pt is atomically replaced, so previous snapshot inodes stay immutable.
            tmp = snapshot.with_suffix(".link")
            tmp.unlink(missing_ok=True)
            os.link(latest, tmp)
            tmp.replace(snapshot)
            log("saved", sha256=digest(snapshot))

    if seen in steps and not (folder / f"state_{seen}.pt").is_file():
        save()
    last = seen
    loss_sum = 0.0
    norms = []
    log("start")
    while seen < total:
        end = min(seen + args.batch, next(t for t in steps if t > seen))
        count = end - seen
        ids, inv = np.unique(np.r_[i[seen:end], j[seen:end]], return_inverse=True)
        a, b = torch.as_tensor(inv, device=device).chunk(2)
        target = torch.as_tensor(y[seen:end], device=device)
        lr = learning_rate(args.lr, end, total)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        scores = charts.train_predict(
            model, ids, seen >= warm, args.frames, seed, seen // args.batch
        )
        loss = pair_loss(scores, a, b, target, log_beta)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            log_beta.clamp_(math.log(0.05), math.log(5.0))
        seen = end
        loss_sum += loss.item() * count
        norms.append(norm.item())
        if seen - last >= 1000 or seen in steps or seen in (args.batch, 256):
            log(
                "train",
                n=seen - last,
                loss=loss_sum / (seen - last),
                lr=lr,
                beta=log_beta.exp().item(),
                grad_p50=float(np.median(norms)),
                grad_p95=float(np.quantile(norms, 0.95)),
                clipped=sum(x > 1 for x in norms),
                updates=len(norms),
                slope=model.njs_slope.item(),
                broadcast_norm=model.conv1.weight[:, 128].norm().item(),
                max_mib=(
                    round(torch.cuda.max_memory_allocated() / 2**20)
                    if device.type == "cuda"
                    else 0
                ),
            )
            last = seen
            loss_sum = 0.0
            norms.clear()
        if seen in steps:
            model.eval()
            with torch.no_grad():
                pred = (
                    charts.predict(model, val, seen > warm, args.frames).cpu().numpy()
                )
            model.train()
            if not np.isfinite(pred).all() or (seen <= warm and pred[:, 1].any()):
                raise ValueError("Invalid predictions")
            path = folder / f"val_{seen}.npz"
            atomic(path, lambda f: np.savez(f, d=pred[:, 0], u=pred[:, 1]))
            log(
                "validation",
                d_std=float(pred[:, 0].std()),
                u_std=float(pred[:, 1].std()),
                sha256=digest(path),
            )
        if (
            seen in steps
            or seen == args.batch
            or seen // 5000 != (seen - count) // 5000
        ):
            save()
        if args.pause_file and args.pause_file.exists() and seen < total:
            if seen not in steps:
                save()
            log("paused")
            return False
    log("done", sha256=digest(latest))
    write_json(
        folder / "done.json",
        dict(
            seed=seed,
            seen=seen,
            sha256=digest(latest),
            elapsed=elapsed + time.monotonic() - start,
        ),
    )
    return True


def main(args):
    if args.batch < 1 or args.frames < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Invalid training hyperparameters")
    os.umask(0o077)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = verify(args.data)
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA required")
        if (
            digest(args.data / "manifest.json") != MANIFEST
            or meta["seeds"] != [0]
            or (args.seeds is not None and args.seeds != [0])
        ):
            raise ValueError("Mismatched worker for the 900k experiment")
        charts = PhaseCharts(args.data, device, meta["n_train"])
        for seed in args.seeds or meta["seeds"]:
            if seed not in meta["seeds"]:
                raise ValueError("seed not present")
            if train_seed(args, meta, charts, seed) is False:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("worker"))
    parser.add_argument("--out", type=Path, default=Path("run"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--frames", type=int, default=128000)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--pause-file", type=Path)
    main(parser.parse_args())
