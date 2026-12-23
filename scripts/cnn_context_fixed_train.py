"""Matched G0/G16 training, with A and the frozen G60 checkpoint rescored on P4 val."""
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
from scripts import cnn_context_train as first  # noqa: E402
from dcr import cnn_history_data as data, cnn_history_train as train  # noqa: E402

ARMS = ("G0", "G16")
REFERENCE = data.RUN_DIR / "context"
OUTPUT = data.RUN_DIR / "context_fixed"


class FixedBranch(first.Branch):
    """Keep the original G initial query and the same 7 s minimum prefix for both arms."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("G")
        self.arm = arm
        if arm == "G16":
            self.history.horizon = 16

    def forward(self, x, hist, p, lengths, **kwargs):
        if self.arm == "G0":
            hist = torch.zeros_like(hist)
        return super().forward(x, hist, p, lengths, **kwargs)


def branches(seed, base, device):
    models, optimizers = {}, {}
    base.local.requires_grad_(False)
    for arm in ARMS:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed + 1)
            model = FixedBranch(arm)
        model.local = base.local
        models[arm] = model.to(device)
        optimizers[arm] = train.optimizer_for(model, "frozen")
    hashes = {first.state_digest(model) for model in models.values()}
    if len(hashes) != 1:
        raise ValueError("Unmatched initializations")
    return models, optimizers, hashes.pop()


def prepare(seed, ref, cache_dir, cache, rows, device):
    """Reconstruct the old sampling plan and check the exact weights, code and metadata."""
    config = json.loads((ref / "context_complete.json").read_text())
    old = json.loads((ref / "G/result.json").read_text())
    warm = ref / "warm/A/final.pt"
    checkpoint = ref / "G/final.pt"
    full = data.sample_plan(rows, seed)
    seen = np.cumsum([0] + [len(x[1]) for x in full])
    start, stop = map(int, np.searchsorted(seen, [first.WARM, first.WARM + first.BUDGET]))
    plan = full[start:stop]
    expected = dict(seed=seed, split_sha256=train.digest(data.SPLIT),
                    cache_sha256=train.digest(cache_dir / "index.json"), warm_sha256=train.digest(warm),
                    warm_steps=start, warm_views=int(seen[start]), warm_budget=first.WARM,
                    schedule_sha256=train.plan_digest(plan), budget=first.BUDGET,
                    steps=len(plan), views=int(seen[stop]-seen[start]), precision="bf16",
                    max_frames=240000, context_train_sha256=train.digest(first.__file__),
                    context_code_sha256=train.digest(ROOT / "dcr/cnn_context.py"))
    if (any(config.get(k) != v for k, v in expected.items())
            or any(old.get(k) != v for k, v in config.items()) or old["arm"] != "G"
            or train.digest(checkpoint) != old["checkpoint_sha256"]
            or train.digest(ref / "G/val_scores.csv") != old["val_scores_sha256"]
            or train.plan_digest(full) != data.PLAN_DIGESTS[seed]
            or cache.index["split_sha256"] != config["split_sha256"]
            or cache.index["manifest_sha256"] != train.digest(data.MANIFEST)):
        raise ValueError("Mismatched reference, inputs or schedule")
    initial = torch.load(warm, map_location="cpu", weights_only=True)
    for key in ("cnn_history", "cnn_history_data", "cnn_history_train", "cnn_history_eval"):
        if initial["config"][key] != train.digest(ROOT / "dcr" / f"{key}.py"):
            raise ValueError(f"Changed {key}")
    if initial["step"] != start or initial["config"]["seed"] != seed:
        raise ValueError("Wrong warm checkpoint")
    base = first.CNNHistory("A", seed)
    base.load_state_dict(initial["model"])
    g60 = first.Branch("G")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    g60.load_state_dict(saved["model"])
    if (first.state_digest(g60.local) != first.state_digest(base.local)
            or saved["config"] != {k: v for k, v in old.items() if k != "checkpoint_sha256"}):
        raise ValueError("G60 does not match A or original G metadata")
    models, opts, init = branches(seed, base, device)
    if init != config["init_sha256"]:
        raise ValueError("Initialization differs from the reference G")
    g60.local = base.local
    g60.to(device).eval().requires_grad_(False)
    config.update(fixed_train_sha256=train.digest(__file__),
                  reference_checkpoint_sha256=old["checkpoint_sha256"])
    return config, plan, base, g60, models, opts


def fit(folder, config, models, opts, plan, cache, device):
    path = folder / "context_latest.pt"
    start = 0
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        start = saved["step"]
        if saved["config"] != config or not 0 <= start <= len(plan):
            raise ValueError("Wrong G0/G16 checkpoint")
        for arm in ARMS:
            models[arm].load_state_dict(saved["models"][arm])
            opts[arm].load_state_dict(saved["optimizers"][arm])
    frozen = first.Features((14 if device.type == "cuda" else 1) * 2**30)
    views = sum(len(item[1]) for item in plan[:start])
    last, tick = start, time.monotonic()
    for step, item in enumerate(plan[start:], start + 1):
        losses = {}
        norms = {}
        for arm in ARMS:
            for group in opts[arm].param_groups:
                group["lr"] = group["base_lr"] * train.multiplier(step-1, len(plan))
            loss, norm = train.train_step(models[arm], opts[arm], cache, item, device,
                                          config["max_frames"], frozen=frozen)
            if not math.isfinite(loss + norm):
                raise FloatingPointError((step, arm, loss, norm))
            losses[arm], norms[arm] = float(loss), float(norm)
        frozen.trim()
        views += len(item[1])
        if step == 1 and losses["G0"] != losses["G16"]:
            raise ValueError("Expected identical initial losses")
        if step == start+1 or step % 25 == 0 or step == len(plan):
            first.save_checkpoint(path, config, models, opts, step)
            row = dict(step=step, views=views, last_loss=losses, grad_norm=norms,
                       seconds_per_paired_step=(time.monotonic()-tick)/(step-last))
            with (folder / "context_events.jsonl").open("a") as log:
                print(json.dumps(row), file=log)
            print(row, flush=True)
            last, tick = step, time.monotonic()


def record(folder, config, base, models, scores, cache, val):
    first.record(folder, config, {"A": base, **models}, scores, cache, val)
    # Keep G60 weights in the immutable reference tree. Only the rescore is new.
    dest = folder / "G60"
    dest.mkdir(exist_ok=True)
    path = dest / "val_scores.csv"
    frame = pd.DataFrame.from_dict(scores["G60"], orient="index", columns=["score", "score_p02"])
    frame = frame.loc[val.ids]
    frame["n_frames"] = [cache.frames[i] for i in val.ids]
    train.save_file(path, lambda tmp: frame.to_csv(tmp, index_label="beatmap_id"))
    result = dict(config, arm="G60", checkpoint_sha256=config["reference_checkpoint_sha256"],
                  val_scores_sha256=train.digest(path), validation=val.evaluate(frame.score.to_dict()),
                  validation_p02=val.evaluate(frame.score_p02.to_dict()))
    train.dump(dest / "result.json", result)
    print("G60", result["validation"], result["validation_p02"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(3), required=True)
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=data.CACHE_DIR)
    parser.add_argument("--check-only", action="store_true", help="Validate the reference on CPU")
    args = parser.parse_args()
    device = torch.device("cpu" if args.check_only else "cuda")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 required")
    ref, folder = (p / str(args.seed) for p in (args.reference_dir, args.run_dir))
    if folder.resolve() == ref.resolve():
        raise ValueError("Use a separate run directory")
    cache = data.ChartCache(args.cache_dir)
    rows = data.load_records()
    rows = rows[rows.split.isin(["train", "val"])]
    cfg, plan, base, g60, models, opts = prepare(args.seed, ref, args.cache_dir, cache, rows, device)
    print(cfg, flush=True)
    if args.check_only:
        return
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "context.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = folder / "context_config.json"
        if path.exists() and json.loads(path.read_text()) != cfg:
            raise ValueError("Mismatched run config")
        if (folder / "context_complete.json").exists():
            print("Already completed", folder)
            return
        train.dump(path, cfg)
        frozen_hash = first.state_digest(base.local)
        fit(folder, cfg, models, opts, plan, cache, device)
        if first.state_digest(base.local) != frozen_hash:
            raise ValueError("Changed local CNN weights")
        val = train.EvalSet(rows, "val")
        scores = first.validate({"A": base, **models, "G60": g60}, cache, val, device, cfg["max_frames"])
        record(folder, cfg, base, models, scores, cache, val)
        train.dump(folder / "context_complete.json", cfg)


if __name__ == "__main__":
    main()
