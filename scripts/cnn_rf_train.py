"""P4 training for the 15-input CNN and the full-chart raw skip variants."""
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
from dcr import cnn_history_data as data, cnn_history_train as train  # noqa: E402
from dcr.cnn_dan_eval import target_set  # noqa: E402
from dcr.cnn_history_eval import development_rows  # noqa: E402
from dcr.cnn_rf import ARMS, RADII, SCALE, TAILS, TARGET, ReceptiveCNN  # noqa: E402
from scripts import cnn_input_train as old  # noqa: E402
from scripts.cnn_rf_stats import STATS  # noqa: E402

OUTPUT = STATS.parent
MAX_FRAMES = old.MAX_FRAMES


def prepare(seed, device):
    cache, val, prefix, cfg = old.prepare(seed, old.OD_TABLE, data.CACHE_DIR)
    dan = target_set(val, TARGET)
    plan = data.sample_plan(development_rows(with_train=True), seed)
    if (train.plan_digest(plan) != data.PLAN_DIGESTS[seed] or len(dan.y) != 43524
            or train.plan_digest(plan[:len(prefix)]) != cfg["schedule_sha256"]):
        raise ValueError("P4 comparison schedule or target changed")
    stats = json.loads(STATS.read_text())
    if (stats["split_sha256"] != cfg["split_sha256"] or stats["cache_sha256"] != cfg["cache_sha256"]
            or stats["charts"] != cfg["scaler"]["charts"] or stats["channels"] != list(data._SPEC.names)):
        raise ValueError("Raw statistics mismatch")
    cfg["sources"].update({k: train.digest(ROOT / k) for k in (
        "scripts/cnn_input_train.py", "scripts/cnn_context_train.py", "dcr/cnn_input.py",
        "scripts/master_table_fixed180.py", "dcr/cnn_dan_eval.py", "scripts/cnn_rf_stats.py")})
    cfg.update(precision="bf16" if device.type == "cuda" else "fp32", schedule_sha256=train.plan_digest(plan),
               train_sha256=train.digest(__file__), model_sha256=train.digest(ROOT / "dcr/cnn_rf.py"),
               stats_sha256=train.digest(STATS), objective="bt", power=2, scale=SCALE, target=TARGET,
               init_sha256=old.state_digest(ReceptiveCNN("S", seed).local))
    return cache, val, dan, plan, stats, cfg


def load_checkpoint(folder, expected):
    row = json.loads((folder / "result.json").read_text())
    if (any(row.get(k) != v for k, v in expected.items())
            or train.digest(folder / "final.pt") != row["checkpoint_sha256"]
            or train.digest(folder / "val_scores.csv") != row["val_scores_sha256"]):
        raise ValueError(f"Unmatched run at {folder}")
    saved = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    if saved["config"] != expected:
        raise ValueError(f"Unmatched checkpoint at {folder}")
    return saved["model"], row


def initialize(ctx, arm, stage):
    _, _, _, _, stats, common = ctx
    seed = common["seed"]
    if stage not in ("warm", "joint") or stage == "warm" and arm not in TAILS:
        raise ValueError((arm, stage))
    steps, views = data.SCHEDULES[seed][int(stage == "joint")]
    model = ReceptiveCNN(arm, seed, stats)
    if old.state_digest(model.local) != common["init_sha256"]:
        raise ValueError("Different initial CNN weights")
    cfg = dict(common, stage=stage, arm=arm, steps=steps, views=views,
               budget=100000 if stage == "warm" else 300000,
               field=model.field, channels=15, raw_channels=20 if arm.startswith("R") else 0,
               parameters=sum(p.numel() for p in model.parameters()),
               attention_sha256=train.digest(ROOT / "dcr/cnn_rf_attention.py") if arm in RADII else None,
               attn_init_sha256=old.state_digest(model.attention) if arm in RADII else None)
    if stage == "joint":
        source = arm if arm in TAILS else "S"
        warm, warm_cfg = initialize(ctx, source, "warm")
        state, row = load_checkpoint(OUTPUT / str(seed) / source / "warm", warm_cfg)
        warm.load_state_dict(state)
        model.local.load_state_dict(warm.local.state_dict())
        cfg.update(warm_sha256=row["checkpoint_sha256"], warm_loss=row["probes"][-1]["loss"])
    return model, cfg


def load_final(seed, arm, device):
    device = torch.device(device)
    ctx = prepare(seed, torch.device("cuda"))  # Match the archived training precision.
    model, cfg = initialize(ctx, arm, "joint")
    state, _ = load_checkpoint(OUTPUT / str(seed) / arm, cfg)
    model.load_state_dict(state)
    return model.to(device).eval(), *ctx[:3]


@torch.inference_mode()
def predict(model, cache, ids, device):
    scores = {}
    for batch in train.groups(ids, cache.frames, MAX_FRAMES):
        scores.update(zip(batch, train.forward(model, cache, batch, device).tolist(), strict=True))
    return scores


@torch.inference_mode()
def probe(model, cache, plan, device, step, views):
    # Reuse one prediction per distinct chart, retaining every occurrence and weight.
    sample = plan[:256]
    ids = sorted({i for row in sample for i in row[0]})
    scores = predict(model.eval(), cache, ids, device)
    logits, targets, weights = [], [], []
    for charts, ia, ib, y, w in sample:
        d = np.array([scores[i] for i in charts], dtype=np.float64)
        logits.append(d[ib]-d[ia])
        targets.append(y)
        weights.append(w)
    logit, y, w = (np.concatenate(rows) for rows in (logits, targets, weights))
    loss = float(np.average(np.logaddexp(0, logit)-logit*y, weights=w))
    if not math.isfinite(loss):
        raise FloatingPointError("Invalid training probe loss")
    model.train()
    return dict(step=step, views=views, loss=loss, pairs=len(y), charts=len(ids))


def finish(folder, model, ctx, cfg, probes, device):
    cache, val, dan = ctx[:3]
    scores = predict(model.eval(), cache, val.ids, device)
    table = pd.DataFrame([(i, scores[i], cache.frames[i]) for i in val.ids],
                         columns=["beatmap_id", "score", "n_frames"])
    csv, weight = folder / "val_scores.csv", folder / "final.pt"
    train.save_file(csv, lambda p: table.to_csv(p, index=False))
    train.save_file(weight, lambda p: torch.save(dict(model=model.state_dict(), config=cfg), p))
    row = dict(cfg, probes=probes, checkpoint_sha256=train.digest(weight),
               val_scores_sha256=train.digest(csv), dan=dan.evaluate(scores), validation=val.evaluate(scores))
    train.dump(folder / "result.json", row)
    print("Complete", folder, row["dan"], row["validation"], flush=True)


def fit(folder, ctx, arm, stage, device):
    cache, _, _, plan, _, common = ctx
    model, cfg = initialize(ctx, arm, stage)
    cfg_path, latest = folder / "config.json", folder / "latest.pt"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != cfg:
        raise ValueError(f"Training settings changed for {folder}")
    if (folder / "result.json").exists():
        load_checkpoint(folder, cfg)
        print("Verified completed", folder, flush=True)
        return
    train.dump(cfg_path, cfg)
    model.to(device).train()
    optimizer = train.optimizer_for(model, stage)
    offset = 0 if stage == "warm" else data.SCHEDULES[common["seed"]][0][0]
    start, end = offset, cfg["steps"]
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["config"] != cfg or not offset <= saved["step"] <= end:
            raise ValueError("Invalid continuation")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        probes, start = saved["probes"], saved["step"]
    else:
        probes = [probe(model, cache, plan, device, offset, sum(len(x[1]) for x in plan[:offset]))]
        if stage == "joint" and abs(probes[0]["loss"] - cfg["warm_loss"]) > 1e-6:
            raise ValueError(f"Warm insertion drift {probes[0]} versus {cfg['warm_loss']}")
    print("Started", cfg["seed"], arm, stage, start, "probe", probes[-1], flush=True)
    views = sum(len(x[1]) for x in plan[:start])
    prev, tick = start, time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(start+1, end+1):
        item = plan[step-1]
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * train.multiplier(step-offset-1, end-offset)
        loss, norm = train.train_step(model, optimizer, cache, item, device, MAX_FRAMES)
        if not math.isfinite(loss+norm):
            raise FloatingPointError((step, loss, norm))
        views += len(item[1])
        check = step == end or views // 50000 > probes[-1]["views"] // 50000
        if check:
            probes.append(probe(model, cache, plan, device, step, views))
            print("Probe", probes[-1], flush=True)
        if check or step == start+1 or step % 100 == 0:
            train.save_file(latest, lambda p: torch.save(dict(config=cfg, step=step, probes=probes,
                            model=model.state_dict(), optimizer=optimizer.state_dict()), p))
            row = dict(step=step, views=views, loss=loss, grad_norm=norm, probe=probes[-1],
                       seconds_per_step=(time.monotonic()-tick)/(step-prev),
                       peak_gib=torch.cuda.max_memory_allocated()/2**30 if device.type == "cuda" else 0.)
            with (folder / "events.jsonl").open("a") as stream:
                print(json.dumps(row, allow_nan=False), file=stream)
            print(arm, step, views, round(row["seconds_per_step"], 3), round(row["peak_gib"], 2), flush=True)
            prev, tick = step, time.monotonic()
    if views != cfg["views"] or probes[-1]["step"] != end:
        raise ValueError("Incomplete training schedule")
    finish(folder, model, ctx, cfg, probes, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(3), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--stage", choices=("warm", "joint", "both"), default="both")
    args = parser.parse_args()
    device = torch.device("cuda")
    ctx = prepare(args.seed, device)
    stages = ("warm", "joint") if args.stage == "both" and args.arm in TAILS else (
        "joint" if args.stage == "both" else args.stage,)
    for stage in stages:
        path = OUTPUT / str(args.seed) / args.arm
        folder = path / "warm" if stage == "warm" else path
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "train.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fit(folder, ctx, args.arm, stage, device)


if __name__ == "__main__":
    main()
