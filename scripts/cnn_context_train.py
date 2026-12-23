"""Frozen 50 Hz CNN, P4 validation only. Run after cnn_history_train --stage warm."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_data as data, cnn_history_train as train  # noqa: E402
from dcr.cnn_context import ContextCNN  # noqa: E402
from dcr.cnn_history import CNNHistory, square_threshold  # noqa: E402

ARMS = "CDEG"
WARM, BUDGET = 100000, 50000


class Branch(ContextCNN):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(16 if arm == "D" else 60, fixed_query=arm == "G")
        self.arm = arm

    def forward(self, x, hist, p, lengths, **kwargs):
        if self.arm == "C":
            hist = torch.zeros_like(hist)
        return super().forward(x, hist, p, lengths, **kwargs)


def state_digest(model):
    h = hashlib.sha256()
    for name, val in model.state_dict().items():
        h.update(name.encode())
        h.update(val.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def branches(seed, base, device):
    models, optimizers = {}, {}
    initial = set()
    for arm in ARMS:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed + 1)
            model = Branch(arm)
        model.local = base.local
        model.local.requires_grad_(False)
        initial.add(state_digest(model))
        models[arm] = model.to(device)
        optimizers[arm] = train.optimizer_for(model, "frozen")
    if len(initial) != 1:
        raise ValueError("Unmatched branch initializations")
    return models, optimizers, initial.pop()


class Features(OrderedDict):
    """Bound host memory between steps. Keep all charts of a step for all four arms."""

    def __init__(self, max_bytes):
        super().__init__()
        self.max_bytes, self.size = max_bytes, 0

    @staticmethod
    def cost(features):
        return sum(t.numel()*t.element_size() for t in features)

    def __getitem__(self, key):
        self.move_to_end(key)
        return super().__getitem__(key)

    def __setitem__(self, key, value):
        self.size += self.cost(value)
        super().__setitem__(key, value)

    def trim(self):
        while self.size > self.max_bytes:
            self.size -= self.cost(self.popitem(last=False)[1])


def save_checkpoint(path, config, models, optimizers, step):
    state = dict(config=config, step=step,
                 models={arm: m.state_dict() for arm, m in models.items()},
                 optimizers={arm: opt.state_dict() for arm, opt in optimizers.items()})
    train.save_file(path, lambda f: torch.save(state, f))


def fit(folder, config, models, optimizers, plan, cache, device):
    path = folder / "context_latest.pt"
    start = 0
    if path.exists():
        prev = torch.load(path, map_location="cpu", weights_only=True)
        if prev["config"] != config or not 0 <= prev["step"] <= len(plan):
            raise ValueError("Mismatched context checkpoint")
        start = prev["step"]
        for arm in ARMS:
            models[arm].load_state_dict(prev["models"][arm])
            optimizers[arm].load_state_dict(prev["optimizers"][arm])
    frozen = Features((14 if device.type == "cuda" else 1) * 2**30)
    views = sum(len(x[1]) for x in plan[:start])
    tick, last = time.monotonic(), start
    print("Training four frozen branches", start, len(plan), flush=True)
    for step, item in enumerate(plan[start:], start+1):
        losses = {}
        for arm, model in models.items():
            optimizer = optimizers[arm]
            for param_group in optimizer.param_groups:
                param_group["lr"] = param_group["base_lr"] * train.multiplier(step-1, len(plan))
            loss, norm = train.train_step(model, optimizer, cache, item, device,
                                          config["max_frames"], frozen=frozen)
            if not math.isfinite(loss+norm):
                raise FloatingPointError((step, arm, loss, norm))
            losses[arm] = loss
        views += len(item[1])
        frozen.trim()
        if step == start+1 or step % 25 == 0 or step == len(plan):
            save_checkpoint(path, config, models, optimizers, step)
            msg = dict(step=step, views=views, last_loss=losses,
                       seconds_per_paired_step=(time.monotonic()-tick)/(step-last))
            with (folder / "context_events.jsonl").open("a") as log:
                print(json.dumps(msg), file=log)
            print(msg, flush=True)
            tick, last = time.monotonic(), step


@torch.no_grad()
def validate(models, cache, val, device, max_frames):
    scores = {k: {} for k in models}
    for model in models.values():
        model.eval()
    for ids in train.groups(val.ids, cache.frames, max_frames):
        x, hist, p, lengths = [v.to(device) for v in cache.batch(ids)]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            features = models["A"].local(x, lengths)
            for arm, model in models.items():
                main, info = model(None, hist, p, lengths, local_features=features, return_details=True)
                other, _ = square_threshold(info["r"], p, delta=.04)
                scores[arm].update(zip(ids, zip(main.tolist(), other.tolist())))
    return scores


def record(folder, config, models, scores, cache, val):
    for arm, model in models.items():
        dest = folder / arm
        dest.mkdir(exist_ok=True)
        path = dest / "val_scores.csv"
        frame = pd.DataFrame.from_dict(scores[arm], orient="index", columns=["score", "score_p02"])
        frame = frame.loc[val.ids]
        frame["n_frames"] = [cache.frames[bid] for bid in val.ids]
        train.save_file(path, lambda tmp: frame.to_csv(tmp, index_label="beatmap_id"))
        stats = dict(config, arm=arm, val_scores_sha256=train.digest(path),
                     validation=val.evaluate(frame.score.to_dict()),
                     validation_p02=val.evaluate(frame.score_p02.to_dict()))
        if arm == "A":
            stats.update(steps=0, views=0, init_sha256=None)
        else:
            weights = dest / "final.pt"
            train.save_file(weights, lambda tmp: torch.save(dict(model=model.state_dict(), config=stats), tmp))
            stats["checkpoint_sha256"] = train.digest(weights)
        train.dump(dest / "result.json", stats)
        print(arm, stats["validation"], stats["validation_p02"], flush=True)


def run(args, folder):
    seed, device = args.seed, torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected BF16 support")
    cache = data.ChartCache(args.cache_dir)
    rows = data.load_records()
    rows = rows[rows.split.isin(["train", "val"])]
    val = train.EvalSet(rows, "val")
    warm = folder / "warm/A/final.pt"
    initial = torch.load(warm, map_location="cpu", weights_only=True)
    full = data.sample_plan(rows, seed)
    seen = np.cumsum([0]+[len(x[1]) for x in full])
    start, stop = map(int, np.searchsorted(seen, [WARM, WARM+BUDGET]))
    plan = full[start:stop]
    expected = dict(seed=seed, arm="A", stage="warm", start=0, stop=start,
                    precision="bf16" if device.type == "cuda" else "fp32",
                    split_sha256=train.digest(data.SPLIT), cache_sha256=train.digest(args.cache_dir/"index.json"),
                    schedule_sha256=data.PLAN_DIGESTS[seed])
    for key in ("cnn_history", "cnn_history_data", "cnn_history_train", "cnn_history_eval"):
        expected[key] = train.digest(ROOT / "dcr" / f"{key}.py")
    if (cache.index["split_sha256"] != expected["split_sha256"]
            or cache.index["manifest_sha256"] != train.digest(data.MANIFEST)
            or train.plan_digest(full) != expected["schedule_sha256"]
            or data.SCHEDULES[seed][0] != (start, seen[start])
            or initial["step"] != start or any(initial["config"].get(k) != v for k, v in expected.items())):
        raise ValueError("Warm weights, schedule or cache do not match the P4 protocol")
    base = CNNHistory("A", seed)
    base.load_state_dict(initial["model"])
    local_hash = state_digest(base.local)
    models, optimizers, init_hash = branches(seed, base, device)
    config = dict(seed=seed, split_sha256=expected["split_sha256"], cache_sha256=expected["cache_sha256"],
                  warm_sha256=train.digest(warm), warm_steps=start, warm_views=int(seen[start]), warm_budget=WARM,
                  init_sha256=init_hash, schedule_sha256=train.plan_digest(plan), budget=BUDGET,
                  steps=len(plan), views=int(seen[stop]-seen[start]), precision=expected["precision"],
                  max_frames=args.max_frames, context_train_sha256=train.digest(__file__),
                  context_code_sha256=train.digest(ROOT / "dcr/cnn_context.py"))
    config_path = folder / "context_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Refusing to mix context experiments")
    train.dump(config_path, config)
    print(config, os.environ.get("SLURM_JOB_ID"), flush=True)
    fit(folder, config, models, optimizers, plan, cache, device)
    if state_digest(base.local) != local_hash:
        raise ValueError("Frozen local weights changed")
    models = {"A": base, **models}
    scores = validate(models, cache, val, device, args.max_frames)
    record(folder, config, models, scores, cache, val)
    train.dump(folder / "context_complete.json", config)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, choices=range(3), required=True)
    ap.add_argument("--cache-dir", type=Path, default=data.CACHE_DIR)
    ap.add_argument("--run-dir", type=Path, default=data.RUN_DIR/"context")
    ap.add_argument("--max-frames", type=int, default=240000)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = ap.parse_args()
    folder = args.run_dir / str(args.seed)
    with (folder / "context.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, folder)
