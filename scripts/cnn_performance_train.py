"""P4 19-channel BT and ACC-conditioned CNN comparisons. Train and validate only."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_data as data, cnn_history_train as train  # noqa: E402
from dcr import cnn_performance_data as sampler, cnn_performance_eval as evaluation  # noqa: E402
from dcr.cnn_history_eval import development_rows, validation_set  # noqa: E402
from dcr.cnn_performance_loss import group_loss, performance  # noqa: E402
from scripts.cnn19_train import CNN19, NotesTimingSV  # noqa: E402

OUTPUT = data.RUN_DIR / "performance"
ARMS = {"A": ("bt", 2), "B": ("variance", 1), "C": ("variance", 2),
        "D": ("logistic", 1), "E": ("logistic", 2)}
# Match the variance of a logistic residual to the training-only two-way
# fixed-effect residual variance, separately for each transformed ACC scale.
RESIDUAL_VAR = {1: .00013003734482247345, 2: .0009666308560923447}
TAU = {p: math.sqrt(3 * v) / math.pi for p, v in RESIDUAL_VAR.items()}
BT_SCALE = .4
SOURCES = (
    "dcr/cnn_history.py", "dcr/cnn_history_data.py", "dcr/cnn_history_eval.py",
    "dcr/cnn_history_train.py", "dcr/cnn_performance_data.py", "dcr/cnn_performance_loss.py",
    "dcr/cnn_performance_eval.py", "scripts/cnn19_train.py", "scripts/cnn_performance_train.py",
    "scripts/master_table_fixed180.py", "scripts/cnn_history_pool_train.py",
)


def state_digest(model):
    h = hashlib.sha256()
    for name, val in model.state_dict().items():
        h.update(name.encode())
        h.update(val.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def prepare(seed, cache_dir, device, max_frames):
    rows = development_rows(with_train=True)
    val = validation_set(rows)
    rows = rows.loc[rows.split == "train"].copy()
    cache = data.ChartCache(cache_dir)
    if (train.digest(data.SPLIT) != cache.index["split_sha256"]
            or train.digest(data.MANIFEST) != cache.index["manifest_sha256"]
            or len(rows) != 264933 or rows.beatmap_id.nunique() != 10993
            or not set(rows.beatmap_id).union(val.ids).issubset(cache.ids)):
        raise ValueError("P4 source/cache mismatch")
    full, extra = sampler.sample_plan(rows, seed)
    stop, views = data.SCHEDULES[seed][0]
    digest = train.plan_digest(full)
    if digest != data.PLAN_DIGESTS[seed] or sum(len(item[1]) for item in full[:stop]) != views:
        raise ValueError("Sampling differs from the locked P4 plan")
    h = hashlib.sha256()
    for obs in extra[:stop]:
        for field in obs:
            h.update(len(field).to_bytes(4, "little"))
            h.update(field.tobytes())
    cfg = dict(seed=seed, precision="bf16" if device.type == "cuda" else "fp32",
               max_frames=max_frames, steps=stop, views=views,
               split_sha256=cache.index["split_sha256"], cache_sha256=train.digest(cache_dir/"index.json"),
               schedule_sha256=digest, observations_sha256=h.hexdigest(),
               sources={name: train.digest(ROOT/name) for name in SOURCES},
               init_sha256=state_digest(CNN19("A", seed, scale=BT_SCALE)))
    return NotesTimingSV(cache), rows, val, list(zip(full[:stop], extra[:stop], strict=True)), cfg


def local_forward(model, cache, ids, device):
    x, _, mass, lengths = cache.batch(ids)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        _, r = model.local(x.to(device), lengths.to(device))
    return r, mass.to(device)


def perf_step(model, optimizer, cache, item, obs, device, max_frames, objective, power, tau):
    """Run the CNN once per unique chart, then solve one root per observation."""
    ids = item[0]
    row, gap, group, size = obs
    optimizer.zero_grad(set_to_none=True)
    batches = list(train.groups(ids, cache.frames, max_frames))
    replay = sum(len(b) * max(cache.frames[i] for i in b) for b in batches) > max_frames * 1.5
    # The original row order can repeat any chart at a different ACC.
    lookup = {bid: i for i, bid in enumerate(ids)}
    layout, order = [], []
    for batch in batches:
        index = np.full(len(ids), -1, dtype=np.int64)
        index[[lookup[bid] for bid in batch]] = np.arange(len(batch))
        ix = np.flatnonzero(index[row] >= 0)
        layout.append((batch, torch.as_tensor(index[row[ix]], device=device),
                       torch.as_tensor(gap[ix], device=device)))
        order.extend(ix)
    if len(order) != len(row):
        raise ValueError("Incomplete observations in microbatches")

    def scores(batch, idx, budgets):
        r, mass = local_forward(model, cache, batch, device)
        return performance(r.index_select(0, idx), mass.index_select(0, idx), budgets, power)

    with torch.set_grad_enabled(not replay):
        parts = [scores(*chunk) for chunk in layout]
    if replay:
        for part in parts:
            part.requires_grad_(True)
    z = torch.cat(parts).index_select(0, torch.as_tensor(np.argsort(order), device=device))
    loss = group_loss(z, torch.as_tensor(group, device=device), torch.as_tensor(size, device=device),
                      objective, tau)
    loss.backward()
    if replay:
        for chunk, part in zip(layout, parts, strict=True):
            scores(*chunk).backward(part.grad)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return loss.detach().item(), norm.item()


def train_one(model, opt, cache, entry, device, cfg):
    item, obs = entry
    if cfg["objective"] == "bt":
        return train.train_step(model, opt, cache, item, device, cfg["max_frames"])
    return perf_step(model, opt, cache, item, obs, device, cfg["max_frames"],
                     cfg["objective"], cfg["power"], cfg["tau"])


def calibrated_scalar(rows, train_scores, val_rows, val_scores, power):
    """Give BT's scalar readout the best nonnegative training-only change of units."""
    def values(df, scores):
        part = df.loc[df.player_id.duplicated(keep=False)]
        group = part.groupby("player_id", sort=False).ngroup().to_numpy()
        x = part.beatmap_id.map(scores).to_numpy(dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("Missing scalar scores")
        gap = np.exp(part.loss.to_numpy(dtype=np.float64))
        return group, x, gap

    def centered(x, group):
        return x - (np.bincount(group, weights=x) / np.bincount(group))[group]

    g, score, gap = values(rows, train_scores)
    d = centered(score, g)
    e = centered(gap ** (1. / power), g)
    scale = max(0., (d @ e) / (d @ d)) if np.any(d) else 0.
    gv, dv, gapv = values(val_rows, val_scores)
    theta = evaluation.other_mean(scale * dv - gapv ** (1. / power), gv)
    pred = 1. - np.maximum(0., scale * dv - theta) ** power
    return dict(scale=float(scale), **evaluation._errors(pred, 1. - gapv, "loo"))


@torch.no_grad()
def validate(model, cache, rows, val, device, cfg):
    model.eval()
    charts = {}
    for batch in train.groups(val.ids, cache.frames, cfg["max_frames"]):
        r, p = local_forward(model, cache, batch, device)
        for bid, x, m in zip(batch, r.cpu().numpy(), p.cpu().numpy(), strict=True):
            keep = m > 0
            charts[bid] = (x[keep], m[keep])
    baseline = cfg["objective"] == "bt"
    metrics, table = evaluation.evaluate(rows, val, charts, cfg["power"], baseline=baseline)
    if baseline:
        train_scores = {}
        ids = rows.loc[rows.player_id.duplicated(keep=False), "beatmap_id"].unique().tolist()
        for batch in train.groups(ids, cache.frames, cfg["max_frames"]):
            d = train.forward(model, cache, batch, device)
            train_scores.update(zip(batch, d.tolist(), strict=True))
        val_scores = table.set_index("beatmap_id").score.to_dict()
        metrics["bt_scalar"] = {str(p): calibrated_scalar(rows, train_scores, val.rows, val_scores, p)
                                for p in (1, 2)}
    if metrics["loo_records"] != 21222 or metrics["loo_segments"] != 3319:
        raise ValueError("Wrong LOO coverage")
    return metrics, table


def arm_config(base, arm):
    objective, power = ARMS[arm]
    return dict(base, arm=arm, objective=objective, power=power, tau=TAU[power] if objective == "logistic" else None,
                s=None if arm == "A" else 1., bt_scale=BT_SCALE if arm == "A" else None)


def fit(folder, ctx, arm, device):
    cache, rows, val, plan, base = ctx
    cfg = arm_config(base, arm)
    config, result = folder/"config.json", folder/"result.json"
    weights, scores = folder/"final.pt", folder/"val_scores.csv"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError(f"Different experiment in {folder}")
    if result.exists():
        saved = json.loads(result.read_text())
        if (saved["config"] != cfg or saved["checkpoint_sha256"] != train.digest(weights)
                or saved["val_scores_sha256"] != train.digest(scores)):
            raise ValueError("Incomplete or incompatible result")
        print("Already complete", folder, flush=True)
        return
    train.dump(config, cfg)
    model = CNN19("A", cfg["seed"], scale=BT_SCALE)
    if state_digest(model) != cfg["init_sha256"]:
        raise ValueError("Initialization mismatch")
    model.to(device).train()
    opt = train.optimizer_for(model, "warm")
    latest = folder/"latest.pt"
    start = 0
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["config"] != cfg or not 0 <= saved["step"] <= len(plan):
            raise ValueError("Incompatible checkpoint")
        start = saved["step"]
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        del saved
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tick, prev = time.monotonic(), start
    views = sum(len(e[0][1]) for e in plan[:start])
    print("Training", cfg["seed"], arm, "step", start, "job", os.getenv("SLURM_JOB_ID"), flush=True)
    for step, entry in enumerate(plan[start:], start+1):
        for group in opt.param_groups:
            group["lr"] = group["base_lr"] * train.multiplier(step-1, len(plan))
        loss, norm = train_one(model, opt, cache, entry, device, cfg)
        if not math.isfinite(loss+norm):
            raise FloatingPointError((step, loss, norm))
        views += len(entry[0][1])
        if step in (start+1, len(plan)) or step % 100 == 0:
            train.save_file(latest, lambda tmp: torch.save(dict(config=cfg, step=step, model=model.state_dict(),
                                                               optimizer=opt.state_dict()), tmp))
            event = dict(seed=cfg["seed"], arm=arm, step=step, views=views, last_loss=loss, grad_norm=norm,
                         seconds_per_step=(time.monotonic()-tick)/(step-prev),
                         peak_gib=torch.cuda.max_memory_allocated()/2**30 if device.type == "cuda" else 0.)
            with (folder/"events.jsonl").open("a") as stream:
                print(json.dumps(event, allow_nan=False), file=stream)
            print(event, flush=True)
            tick, prev = time.monotonic(), step
    if views != cfg["views"]:
        raise ValueError("Incomplete training")
    train.save_file(weights, lambda tmp: torch.save(dict(model=model.state_dict(), config=cfg), tmp))
    metrics, table = validate(model, cache, rows, val, device, cfg)
    train.save_file(scores, lambda tmp: table.to_csv(tmp, index=False))
    train.dump(result, dict(config=cfg, metrics=metrics, checkpoint_sha256=train.digest(weights),
                            val_scores_sha256=train.digest(scores)))
    print("Complete", cfg["seed"], arm, "NLL", metrics["nll"], "LOO MAE pp", metrics["loo_mae_pp"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--run-dir", type=Path, default=OUTPUT)
    ap.add_argument("--cache-dir", type=Path, default=data.CACHE_DIR)
    ap.add_argument("--max-frames", type=int, default=480000)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--check-only", action="store_true", help="Run a real, discarded update for each arm")
    args = ap.parse_args()
    if args.max_frames < 1 or len(set(args.arms)) != len(args.arms):
        ap.error("Invalid frame budget or duplicate arm")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected CUDA BF16 support")
    ctx = prepare(args.seed, args.cache_dir, device, args.max_frames)
    print("Prepared", ctx[-1], flush=True)
    for arm in args.arms:
        if args.check_only:
            model = CNN19("A", args.seed, scale=BT_SCALE).to(device)
            opt = train.optimizer_for(model, "warm")
            cfg = arm_config(ctx[-1], arm)
            loss, norm = train_one(model, opt, ctx[0], ctx[3][0], device, cfg)
            if not math.isfinite(loss+norm) or norm <= 0:
                raise FloatingPointError((arm, loss, norm))
            print("Preflight", args.seed, arm, loss, norm, flush=True)
            del model, opt
            continue
        folder = args.run_dir / str(args.seed) / arm
        folder.mkdir(exist_ok=True, parents=True)
        with (folder/"training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fit(folder, ctx, arm, device)


if __name__ == "__main__":
    main()
