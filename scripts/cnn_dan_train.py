"""Matched P4 BT ablations at fixed square 0.4. The 96.5% cut applies only to validation."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import sys
import time

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_data as data, cnn_history_train as train  # noqa: E402
from dcr.cnn_dan import ARMS, SCALES, TARGET, DanCNN  # noqa: E402
from dcr.cnn_dan_eval import target_set  # noqa: E402
from scripts import cnn_input_train as old  # noqa: E402

OUTPUT = data.RUN_DIR / "dan04"
OD_TABLE, OD_DIGEST = old.OD_TABLE, old.OD_DIGEST
BUDGET, MAX_FRAMES = old.BUDGET, old.MAX_FRAMES
POWERS = (2,)


class Inputs(old.Inputs):
    def batch(self, ids):
        x, od, p, lengths = super().batch(ids)
        # The A20 cache is immutable. Discard Kiai before device transfer.
        return x[:, :19].contiguous(), od, p, lengths


def prepare(seed, device, od_path=OD_TABLE, cache_dir=data.CACHE_DIR, max_frames=MAX_FRAMES):
    cache, val, plan, cfg = old.prepare(seed, od_path, cache_dir)
    dan = target_set(val, TARGET)
    if len(dan.y) != 43524 or cfg["scaler"]["charts"] != 10993:
        raise ValueError("Changed P4 target or OD coverage")
    cfg["sources"].update({f: train.digest(ROOT / f) for f in (
        "dcr/cnn_dan_eval.py", "scripts/master_table_fixed180.py",
        "scripts/cnn_input_train.py", "scripts/cnn_context_train.py", "dcr/cnn_input.py")})
    cfg.update(target=TARGET, objective="bt", precision="bf16" if device.type == "cuda" else "fp32",
               max_frames=max_frames, train_sha256=train.digest(__file__),
               model_sha256=train.digest(ROOT / "dcr/cnn_dan.py"),
               init_sha256=old.state_digest(DanCNN(2, "base", seed)))
    return Inputs(cache.cache, cache.od), val, dan, plan, cfg


@torch.inference_mode()
def evaluate(folder, model, cache, val, dan, device, cfg):
    model.eval()
    scores = {}
    for ids in train.groups(val.ids, cache.frames, cfg["max_frames"]):
        out = train.forward(model, cache, ids, device)
        scores.update(zip(ids, out.tolist(), strict=True))
    metrics = dict(dan=dan.evaluate(scores), validation=val.evaluate(scores))
    table = pd.DataFrame([(i, scores[i], cache.frames[i]) for i in val.ids],
                         columns=["beatmap_id", "score", "n_frames"])
    csv, weights = folder / "val_scores.csv", folder / "final.pt"
    train.save_file(csv, lambda p: table.to_csv(p, index=False))
    train.save_file(weights, lambda p: torch.save(dict(model=model.state_dict(), config=cfg), p))
    train.dump(folder / "result.json", dict(cfg, **metrics, od_slope=model.od_slope.item(),
               val_scores_sha256=train.digest(csv), checkpoint_sha256=train.digest(weights)))
    print("Complete", cfg["seed"], cfg["power"], cfg["arm"], metrics, flush=True)


def fit(folder, power, arm, ctx, device, *, check_only=False):
    cache, val, dan, plan, common = ctx
    cfg = dict(common, power=power, scale=SCALES[power], arm=arm)
    manifest, result, last = (folder / f for f in ("config.json", "result.json", "latest.pt"))
    if not check_only:
        if manifest.exists() and json.loads(manifest.read_text()) != cfg:
            raise ValueError(f"Incompatible run in {folder}")
        if result.exists():
            r = json.loads(result.read_text())
            if (any(r[k] != v for k, v in cfg.items())
                    or r["checkpoint_sha256"] != train.digest(folder / "final.pt")
                    or r["val_scores_sha256"] != train.digest(folder / "val_scores.csv")):
                raise ValueError(f"Invalid completed run in {folder}")
            print("Already complete", folder, flush=True)
            return
        train.dump(manifest, cfg)
    model = DanCNN(power, arm, cfg["seed"])
    if old.state_digest(model) != cfg["init_sha256"]:
        raise ValueError("Mismatched initialization")
    model.to(device).train()
    optimizer = train.optimizer_for(model, "warm")
    start = 0
    if not check_only and last.exists():
        ckpt = torch.load(last, map_location="cpu", weights_only=True)
        if ckpt["config"] != cfg or not 0 <= ckpt["step"] <= len(plan):
            raise ValueError(f"Invalid checkpoint in {folder}")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start = ckpt["step"]
    views = sum(len(item[1]) for item in plan[:start])
    tick, prev = time.monotonic(), start
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print("Training", cfg["seed"], power, arm, "at step", start, flush=True)
    for step, item in enumerate(plan[start:], start + 1):
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * train.multiplier(step - 1, len(plan))
        loss, norm = train.train_step(model, optimizer, cache, item, device, cfg["max_frames"])
        if not math.isfinite(loss+norm):
            raise FloatingPointError((step, loss, norm))
        views += len(item[1])
        if check_only:
            if norm <= 0:
                raise ValueError("Zero gradient in preflight")
            print("Preflight", cfg["seed"], power, arm, loss, norm, flush=True)
            return
        if step in (start+1, len(plan)) or step % 100 == 0:
            train.save_file(last, lambda p: torch.save(dict(config=cfg, step=step, model=model.state_dict(),
                                                              optimizer=optimizer.state_dict()), p))
            row = dict(seed=cfg["seed"], power=power, arm=arm, step=step, views=views, last_loss=loss,
                       grad_norm=norm, seconds_per_step=(time.monotonic()-tick)/(step-prev),
                       peak_gib=torch.cuda.max_memory_allocated(device)/2**30 if device.type == "cuda" else 0.,
                       od_slope=model.od_slope.item())
            with (folder / "events.jsonl").open("a") as stream:
                print(json.dumps(row, allow_nan=False), file=stream)
            print(row, flush=True)
            tick, prev = time.monotonic(), step
    if len(plan) != cfg["steps"] or views != cfg["views"]:
        raise ValueError("Incomplete P4 sampling schedule")
    evaluate(folder, model, cache, val, dan, device, cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    ap.add_argument("--power", type=int, choices=POWERS, default=2)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--run-dir", type=Path, default=OUTPUT)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    ap.add_argument("--check-only", action="store_true", help="Run one discarded update per arm")
    args = ap.parse_args()
    if args.max_frames < 1 or len(args.arms) != len(set(args.arms)):
        ap.error("Invalid frame limit or duplicate arms")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected CUDA BF16")
    ctx = prepare(args.seed, device, max_frames=args.max_frames)
    print("Prepared", ctx[-1], ctx[2].coverage, flush=True)
    for arm in args.arms:
        folder = args.run_dir / f"p{args.power}" / str(args.seed) / arm
        if args.check_only:
            fit(folder, args.power, arm, ctx, device, check_only=True)
            continue
        folder.mkdir(exist_ok=True, parents=True)
        with (folder / "training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fit(folder, args.power, arm, ctx, device)


if __name__ == "__main__":
    main()
