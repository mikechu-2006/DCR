"""Audit fixed-budget validation endpoints and record the primary arm before testing."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_data as data  # noqa: E402
from dcr.cnn_history_eval import (  # noqa: E402
    ARMS, CONTRASTS, SEEDS, _read_scores, paired_contrast, add_run_arguments,
    development_rows, result_directory, validation_set,
)
from dcr.cnn_history_train import digest, dump  # noqa: E402


def validate(run_dir, seeds, val, *, legacy=False):
    """Use validation only. Intervals condition on the fitted validation scales."""
    models, losses = {}, {}
    reference, frames = {}, None
    schedules = data.LEGACY_SCHEDULES if legacy else data.SCHEDULES
    if not legacy:
        reference["split_sha256"] = digest(data.SPLIT)
    for seed in seeds:
        root = run_dir / str(seed)
        warm = digest(root / "warm/A/final.pt")
        warm_budget, joint_budget = schedules[seed]
        stages = [("joint", a) for a in ARMS]
        if seed == 0:
            stages.extend([("warm", "A")] + [("frozen", a) for a in ARMS[1:]])
        for stage, arm in stages:
            path = root / stage / arm
            key = f"{seed}/{stage}/{arm}"
            ckpt = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
            cfg = ckpt["config"]
            events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
            last = events[-1]
            if (cfg["seed"], cfg["stage"], cfg["arm"]) != (seed, stage, arm):
                raise ValueError(f"Unexpected checkpoint identity in {key}")
            if (last["event"] != "done" or last["step"] != cfg["stop"]
                    or ckpt["step"] != cfg["stop"] or last["views"] != last["total_views"]):
                raise ValueError(f"Incomplete endpoint in {key}")
            if not legacy and (cfg.get("split_sha256") != reference["split_sha256"]
                               or cfg.get("schedule_sha256") != data.PLAN_DIGESTS[seed]):
                raise ValueError(f"Wrong P4 split or schedule in {key}")
            expected = {"warm": warm_budget, "joint": joint_budget}.get(stage)
            if expected and (last["step"], last["views"]) != expected:
                raise ValueError(f"Wrong exposure in {key}")
            if stage != "warm" and cfg["warm_sha256"] != warm:
                raise ValueError(f"Wrong starting weights in {key}")
            for field in ("cache_sha256", "max_frames", "query_chunk", "precision",
                          "cnn_history", "cnn_history_eval", "cnn_history_data", "cnn_history_train",
                          "schedule_sha256"):
                group = (seed, field) if field == "schedule_sha256" else field
                if reference.setdefault(group, cfg[field]) != cfg[field]:
                    raise ValueError(f"Mismatched {field} in {key}")
            if not all(torch.isfinite(t).all() for t in ckpt["model"].values()):
                raise ValueError(f"Nonfinite parameters in {key}")
            scores, lengths = _read_scores(path / "val_scores.csv", val)
            if frames is None:
                frames = lengths
            if not np.array_equal(frames, lengths):
                raise ValueError(f"Chart lengths changed in {key}")
            metrics = val.evaluate(scores, full=True)
            history = [e for e in events if e["event"] == "val"]
            for name in ("nll", "beta", "acc_record"):
                for saved in (ckpt["val"], history[-1]):
                    if not np.isclose(metrics[name], saved[name], rtol=1e-6, atol=1e-8):
                        raise ValueError(f"Mismatch in {key} validation {name}")
            models[key] = dict(**metrics, views=last["views"], sha256=digest(path / "final.pt"),
                               curve=[[e["views"], e["nll"]] for e in history],
                               diagnostics=history[-1]["diagnostics"])
            if stage == "joint":
                losses.setdefault(arm, []).append(val.losses(val.vector(scores), metrics["beta"]))
    short = frames <= 12000
    short_pair = short[val.ia] & short[val.ib]
    contrasts = {
        f"{a}-{b}": paired_contrast(val, np.subtract(losses[a], losses[b]), short_pair)
        for a, b in CONTRASTS
    }
    means = {a: float(np.mean([models[f"{s}/joint/{a}"]["nll"] for s in seeds])) for a in ARMS}
    primary = min(ARMS[1:], key=means.get) + "-A" if tuple(seeds) == SEEDS else None
    return dict(seeds=seeds, coverage=val.coverage, models=models, val_mean_record_nll=means,
                primary=primary, validation_contrasts=contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    parser.add_argument("--seed-zero-only", action="store_true")
    args = parser.parse_args()
    seeds = (0,) if args.seed_zero_only else SEEDS
    run_dir = result_directory(args)
    val = validation_set(development_rows(args.legacy), args.legacy)
    result = validate(run_dir, seeds, val, legacy=args.legacy)
    path = run_dir / ("validation_seed0.json" if args.seed_zero_only else "validation.json")
    dump(path, result)
    print(path, result["val_mean_record_nll"], result["primary"])


if __name__ == "__main__":
    main()
