"""Matched 100k input ablations on CNN P4 train/validation. One seed per GPU."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_data as data, cnn_history_train as train, cnn_input  # noqa: E402
from dcr.cnn_history_eval import development_rows, validation_set  # noqa: E402
from scripts.cnn_context_train import state_digest  # noqa: E402

ARMS = cnn_input.ARMS
OUTPUT = data.RUN_DIR / "input_ablation"
OD_TABLE = data.RUN_DIR / "input_od.csv"
OD_DIGEST = "6bebfd4501eec9ebbb6c00775ae50f607ae71e0a184d68edd45ef35a7a3bbc58"
BUDGET = 100000
MAX_FRAMES = 480000


def standardize(table, rows, manifest):
    expected = rows[["beatmap_id", "split"]].drop_duplicates().set_index(
        "beatmap_id", verify_integrity=True).sort_index()
    if (not table.index.is_unique or not expected.split.equals(table.split)
            or set(table.split) != {"train", "val"}
            or not table.checksum.equals(manifest.loc[table.index, "checksum"])
            or not table.od.between(0, 10).all()):
        raise ValueError("OD table does not match P4 chart versions and splits")
    training = table.loc[table.split == "train", "od"].to_numpy(dtype=np.float64)
    mu, sigma = float(training.mean()), float(training.std(ddof=0))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Expected a nonconstant training OD distribution")
    return ((table.od-mu)/sigma).astype(np.float32).to_dict(), dict(
        mean=mu, std=sigma, charts=len(training), weighting="one per training chart")


class Inputs:
    """The second batch field carries standardized OD instead of the unused history roll."""

    def __init__(self, cache, od):
        self.cache, self.od, self.frames = cache, od, cache.frames

    def batch(self, ids):
        x, _, p, n = self.cache.batch(ids)
        return x, torch.tensor([self.od[i] for i in ids], dtype=torch.float32), p, n


def prepare(seed, od_path, cache_dir):
    sources = {name: train.digest(ROOT / "dcr" / f"{name}.py") for name in
               ("cnn_history", "cnn_history_train", "cnn_history_data", "cnn_history_eval")}
    rows = development_rows(with_train=True)
    val = validation_set(rows)
    cache = data.ChartCache(cache_dir)
    if (train.digest(od_path) != OD_DIGEST or train.digest(data.SPLIT) != cache.index["split_sha256"]
            or train.digest(data.MANIFEST) != cache.index["manifest_sha256"]
            or tuple(data._SPEC.names) != tuple(
                [f"{kind}_{i}" for kind in ("onset", "hold", "release") for i in range(4)] +
                ["bpm", "beat_sin", "beat_cos", "bar_sin", "bar_cos", "sv", "sv_change", "kiai"])):
        raise ValueError("Unexpected OD file, chart cache or channel layout")
    table = pd.read_csv(od_path, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    manifest = pd.read_csv(data.MANIFEST).set_index("beatmap_id", verify_integrity=True)
    od, scaler = standardize(table, rows, manifest)
    full = data.sample_plan(rows, seed)
    stop, views = data.SCHEDULES[seed][0]
    plan = full[:stop]
    if train.plan_digest(full) != data.PLAN_DIGESTS[seed] or sum(len(i[1]) for i in plan) != views:
        raise ValueError("Mismatched P4 plan")
    config = dict(seed=seed, precision="bf16", max_frames=MAX_FRAMES, budget=BUDGET,
                  split_sha256=cache.index["split_sha256"], cache_sha256=train.digest(cache_dir/"index.json"),
                  train_sha256=train.digest(__file__), model_sha256=train.digest(cnn_input.__file__),
                  sources=sources, od_sha256=OD_DIGEST, scaler=scaler, schedule_sha256=train.plan_digest(plan),
                  steps=stop, views=views, init_sha256=state_digest(cnn_input.InputCNN("full", seed)))
    return Inputs(cache, od), val, plan, config


@torch.no_grad()
def evaluate(folder, model, cache, val, device, cfg):
    model.eval()
    table = {}
    for ids in train.groups(val.ids, cache.frames, cfg["max_frames"]):
        x, od, p, lengths = [v.to(device) for v in cache.batch(ids)]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            main, info = model(x, od, p, lengths, return_details=True)
            other, _ = cnn_input.square_threshold(info["r"], p, delta=.04)
            other = other + info["shift"]
        table.update(zip(ids, zip(main.tolist(), other.tolist())))
    frame = pd.DataFrame.from_dict(table, orient="index", columns=["score", "score_p02"]).loc[val.ids]
    frame["n_frames"] = [cache.frames[i] for i in val.ids]
    path = folder/"val_scores.csv"
    train.save_file(path, lambda tmp: frame.to_csv(tmp, index_label="beatmap_id"))
    result = dict(cfg, val_scores_sha256=train.digest(path), od_slope=model.od_slope.item(),
                  validation=val.evaluate(frame.score.to_dict()), validation_p02=val.evaluate(frame.score_p02.to_dict()))
    weights = folder/"final.pt"
    train.save_file(weights, lambda tmp: torch.save(dict(model=model.state_dict(), config=cfg), tmp))
    result["checkpoint_sha256"] = train.digest(weights)
    train.dump(folder/"result.json", result)
    print(cfg["arm"], result["validation"], "OD slope", result["od_slope"], flush=True)


def fit(folder, arm, cache, val, plan, config, device):
    cfg = dict(config, arm=arm)
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder/"config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        raise ValueError(f"Different experiment in {folder}")
    if (folder/"result.json").exists():
        result = json.loads((folder/"result.json").read_text())
        if (any(result[k] != v for k, v in cfg.items())
                or result["checkpoint_sha256"] != train.digest(folder/"final.pt")
                or result["val_scores_sha256"] != train.digest(folder/"val_scores.csv")):
            raise ValueError(f"Damaged results in {folder}")
        print("Complete", folder, flush=True)
        return
    train.dump(manifest, cfg)
    model = cnn_input.InputCNN(arm, cfg["seed"])
    if state_digest(model) != cfg["init_sha256"]:
        raise ValueError("Unpaired initialization")
    model.to(device).train()
    optimizer = train.optimizer_for(model, "warm")
    last = folder/"latest.pt"
    start = 0
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["config"] != cfg or not 0 <= saved["step"] <= len(plan):
            raise ValueError("Wrong checkpoint")
        start = saved["step"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
    tick, prev = time.monotonic(), start
    views = sum(len(item[1]) for item in plan[:start])
    print("Training", cfg["seed"], arm, "at step", start, flush=True)
    for step, item in enumerate(plan[start:], start+1):
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * train.multiplier(step-1, len(plan))
        loss, norm = train.train_step(model, optimizer, cache, item, device, cfg["max_frames"])
        if not math.isfinite(loss+norm):
            raise FloatingPointError((step, loss, norm))
        views += len(item[1])
        if step in (start+1, len(plan)) or step % 100 == 0:
            train.save_file(last, lambda tmp: torch.save(dict(config=cfg, step=step, model=model.state_dict(),
                                                              optimizer=optimizer.state_dict()), tmp))
            row = dict(seed=cfg["seed"], arm=arm, step=step, views=views, last_loss=loss, grad_norm=norm,
                       seconds_per_step=(time.monotonic()-tick)/(step-prev), od_slope=model.od_slope.item())
            with (folder/"events.jsonl").open("a") as stream:
                print(json.dumps(row), file=stream)
            print(row, flush=True)
            tick, prev = time.monotonic(), step
    evaluate(folder, model, cache, val, device, cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--run-dir", type=Path, default=OUTPUT)
    ap.add_argument("--cache-dir", type=Path, default=data.CACHE_DIR)
    ap.add_argument("--od-table", type=Path, default=OD_TABLE)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if len(set(args.arms)) != len(args.arms):
        ap.error("Duplicate arms")
    cache, val, plan, cfg = prepare(args.seed, args.od_table, args.cache_dir)
    print(cfg, flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected CUDA BF16 support")
    for arm in args.arms:
        folder = args.run_dir / str(args.seed) / arm
        folder.mkdir(exist_ok=True, parents=True)
        with (folder/"training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fit(folder, arm, cache, val, plan, cfg, torch.device("cuda"))


if __name__ == "__main__":
    main()
