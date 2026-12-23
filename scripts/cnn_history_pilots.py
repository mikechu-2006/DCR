#!/usr/bin/env python3
"""Audit CNN P4 arm A pooling pilots on training logs and validation only.

Print a summary, optionally save the complete JSON using --output PATH.
Absent or unfinished runs remain pending. Contrasts include only matched seeds.
Use --legacy to audit the archived H4c width and pooling experiments.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_data as data  # noqa: E402
from dcr.cnn_history_eval import (  # noqa: E402
    SEEDS, _read_scores, add_run_arguments, development_rows, result_directory, validation_set,
)
from dcr.cnn_history_train import digest, dump, plan_digest  # noqa: E402

BASE = "width96"
RUNS = {BASE: SEEDS, "train_p1_0.01": SEEDS, "train_p2_0.2": SEEDS, "train_p2_0.3": SEEDS}
LEGACY_RUNS = {BASE: SEEDS, "width64": SEEDS, "width144": SEEDS,
               "train_p1_0.01": SEEDS, "train_p2_0.3": SEEDS, "train_mean": (0,)}
LEGACY_EXCLUDED = (4962170, 320645)
# Captured from the original A, width and pooling config.json files before the
# P4 migration. Validate historical checkpoints against their own code revision.
LEGACY_HASHES = {
    "cnn_history": "8c3dc338677ba3c5f5031c0f73642e898e1bbb63a787cad8e8172cfbbc1f20a4",
    "cnn_history_data": "a0b06d0adf1cd9ef87fd9081147e2ef1fd4fe8e4d4861de08b7e3f42188a5cdc",
    "cnn_history_train": "0e1bd380188c22ad4c22e7daa2a827e07c295aea3e46a1e280536419d3bdebb1",
    "cnn_history_eval": "f40aa638e50554b005bff3a015dcc0efb3fb90b1dbc1e04c581bc68ac6b237aa",
    "cache_sha256": "ef120b607c120e796ba9ed7de8694294f21bfff92517dfc4c4141a42b869ac57",
}
LEGACY_WIDTH_SHA = "c5bccc01b5bb336dea859ba82387be8778c55baa7468eb1e1cbd08e8aefb7471"
LEGACY_POOL_SHA = "f63d6b0666e652314e79267cf81feccf3d2165073410ec19eed2b721c074c80c"
METRICS = ("nll", "beta", "acc_record")


def folder(root, name, seed):
    return (root if name == BASE else root / "explore" / name) / str(seed) / "warm/A"


def inputs(legacy=False):
    rows = development_rows(legacy, with_train=True)
    train = rows[rows.split == "train"]
    if len(train) != (406694 if legacy else 264933):
        raise ValueError("Unexpected fixed180 training coverage")
    val = validation_set(rows, legacy)
    keep = None
    if legacy:
        omit = [val.pos[i] for i in LEGACY_EXCLUDED]
        keep = ~np.isin(val.ia, omit) & ~np.isin(val.ib, omit)
    return train, val, keep


def check_fields(label, data, expected):
    for k, v in expected.items():
        if k not in data or data[k] != v:
            raise ValueError(f"{label}: {k} = {data.get(k)!r}, expected {v!r}")


def check_metrics(label, data, expected):
    for key in METRICS:
        if not np.isclose(data[key], expected[key], rtol=1e-6, atol=1e-8):
            raise ValueError(f"{label}: {key} disagrees with validation scores")


def check_schedule(path, plan, seen):
    """When copied locally, check the saved schedule arrays as well as the digest."""
    if not path.exists():
        return
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["views"], seen)
        np.testing.assert_array_equal(z["lengths"], [len(x[0]) for x in plan])
        for j, key in enumerate(("ids", "ia", "ib", "y", "weights")):
            np.testing.assert_array_equal(z[key], np.concatenate([x[j] for x in plan]))


def tail_losses(bins, stop):
    # A log line reports the mean since the previous training line. When 75%
    # falls within a bin, report both the overlap-weighted estimate and a check
    # restricted to whole bins, which does not need a within-bin assumption.
    steps = np.array(sorted(bins))
    starts = np.r_[0, steps[:-1]]
    means = np.array([bins[k] for k in steps])
    cut = 3 * stop // 4
    overlap = np.maximum(steps - np.maximum(starts, cut), 0)
    whole = (steps - starts) * (starts >= cut)
    return dict(last_quarter_loss=float(np.average(means, weights=overlap)),
                last_quarter_steps=int(overlap.sum()), partial_steps=int(overlap.sum() - whole.sum()),
                whole_bins_loss=float(np.average(means, weights=whole)), whole_bins_steps=int(whole.sum()))


def read_events(path, seed, seen, width, budget):
    stop, views = budget
    checks = dict(stage="warm", arm="A", seed=seed, total_steps=stop, total_views=views)
    val_steps = {int(np.searchsorted(seen, 50000)), stop}
    train_steps = {1, *range(25, stop + 1, 25), *val_steps}
    events = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if not events or events[-1]["event"] != "done":
        return None
    bins, vals = {}, {}
    prev = None
    for e in events:
        step, event = e["step"], e["event"]
        if not 0 <= step <= stop:
            raise ValueError(f"{path}: invalid training step {step}")
        check_fields(path, e, {**checks, "views": int(seen[step])})
        if event == "start":
            check_fields(path, e, {"parameters": {64: 247425, 96: 505089, 144: 1075905}[width]})
            # On resume, discard work recorded after the checkpoint actually used.
            bins = {k: v for k, v in bins.items() if k <= step}
            vals = {k: v for k, v in vals.items() if k <= step}
            if step and step not in bins:
                raise ValueError(f"{path}: missing pre-resume logs through {step}")
            prev = step
        elif event == "train":
            if prev is None or step <= prev or not np.isfinite([e["loss"], e["grad_norm"]]).all():
                raise ValueError(f"{path}: invalid training log at step {step}")
            bins[step] = e["loss"]
            prev = step
        elif event == "val":
            if step != prev or not np.isfinite([e[k] for k in METRICS]).all():
                raise ValueError(f"{path}: invalid validation at {step}")
            vals[step] = e
        elif event == "error":
            prev = None
        elif event != "done" or step != stop or prev != stop:
            raise ValueError(f"{path}: unexpected event {event} at step {step}")
    if set(bins) != train_steps or set(vals) != val_steps:
        raise ValueError(f"{path}: missing or unexpected training/validation intervals")
    return vals, tail_losses(bins, stop)


def check_sidecar(path, name, seed, stats, baseline, ref_hash, ckpt_hash, views):
    data = json.loads(path.read_text())
    check_fields(path, data, dict(views=views))
    if name.startswith("width"):
        check_fields(path, data, dict(stage="warm", width=int(name[5:]), seed=seed))
        check_metrics(path, data["model"]["val"], stats)
        if ckpt_hash:
            check_fields(path, data["model"], {"sha256": ckpt_hash})
        if "baseline" not in data:
            return  # The width job may have completed before the reference.
        if ref_hash:
            check_fields(path, data["baseline"], {"sha256": ref_hash})
        ref = data["baseline"]["val"]
    else:
        check_fields(path, data, dict(pool=name.removeprefix("train_")))
        check_metrics(path, data["val"], stats)
        ref = data["baseline"]
    if baseline is not None:
        check_metrics(path, ref, baseline)
    if not np.isclose(stats["nll"] - ref["nll"], data["delta_nll"], rtol=0, atol=1e-8):
        raise ValueError(f"{path}: inconsistent validation NLL difference")


def bootstrap(val, mask, diff):
    # Each account carries its original record weights. Average over matched
    # seeds per pair before drawing accounts, without refitting beta.
    _, index = np.unique(val.account[mask], return_inverse=True)
    w = val.weight[mask]
    sizes = np.bincount(index, weights=w)
    totals = np.bincount(index, weights=w * diff[:, mask].mean(0))
    rng = np.random.default_rng(20261201)
    samples = np.empty(2000)
    for j in range(2000):
        sample = rng.integers(len(sizes), size=len(sizes))
        samples[j] = totals[sample].sum() / sizes[sample].sum()
    delta = np.average(diff[:, mask], weights=w, axis=1)
    return dict(mean=float(delta.mean()), by_seed=delta.tolist(), lower=int((delta < 0).sum()),
                higher=int((delta > 0).sum()), ci95=np.quantile(samples, [.025, .975]).tolist())


def summarize(root, *, legacy=False):
    rows, val, keep = inputs(legacy)
    runs = LEGACY_RUNS if legacy else RUNS
    budgets = data.LEGACY_SCHEDULES if legacy else data.SCHEDULES
    if legacy:
        hashes = LEGACY_HASHES
        pool_sha = LEGACY_POOL_SHA
    else:
        hashes = {k: digest(ROOT / "dcr" / f"{k}.py") for k in
                  ("cnn_history", "cnn_history_train", "cnn_history_data", "cnn_history_eval")}
        hashes["split_sha256"] = digest(data.SPLIT)
        pool_sha = digest(ROOT / "scripts/cnn_history_pool_train.py")
    common = dict(**hashes, arm="A", stage="warm", start=0, precision="bf16",
                  max_frames=480000, query_chunk=512)
    results, pending, losses, schedules = {}, {}, {}, {}
    frames = None
    for seed, (warm_budget, joint_budget) in enumerate(budgets):
        stop, views = warm_budget
        plan = seen = None
        ref_file = folder(root, BASE, seed) / "final.pt"
        ref_hash = digest(ref_file) if ref_file.is_file() else None
        for name, seeds in runs.items():
            if seed not in seeds:
                continue
            path = folder(root, name, seed)
            key = f"{name}/{seed}"
            files = ["config.json", "events.jsonl", "val_scores.csv"]
            if name != BASE:
                files.append("width_val.json" if name.startswith("width") else "pool_val.json")
            missing = [f for f in files if not (path / f).is_file()]
            if missing:
                pending[key] = "missing " + ", ".join(missing)
                continue
            cfg = json.loads((path / "config.json").read_text())
            if plan is None:
                plan = data.sample_plan(rows, seed)
                seen = np.cumsum([0] + [len(item[3]) for item in plan])
                if ((len(plan), seen[-1]) != joint_budget or
                        (int(np.searchsorted(seen, 100000)), seen[stop]) != warm_budget):
                    raise ValueError(f"Unmatched training exposure for seed {seed}")
                schedules[seed] = plan_digest(plan)
                if not legacy and schedules[seed] != data.PLAN_DIGESTS[seed]:
                    raise ValueError(f"Wrong P4 comparison schedule for seed {seed}")
            check_schedule(path.parents[1] / "schedule.npz", plan, seen)
            common.setdefault("cache_sha256", cfg["cache_sha256"])
            expected = dict(common, seed=seed, stop=stop, schedule_sha256=schedules[seed])
            width = int(name[5:]) if name.startswith("width") else 96
            if width != 96:
                expected.update(width=width, width_script_sha256=LEGACY_WIDTH_SHA)
            if name.startswith("train_"):
                expected.update(pool=name[6:], pool_script_sha256=pool_sha)
                if ref_hash:
                    expected["reference_sha256"] = ref_hash
            if cfg.get("width", 96) != width or cfg.get("pool") != expected.get("pool"):
                raise ValueError(f"{path}: wrong model or pooling rule")
            check_fields(path, cfg, expected)
            checked = read_events(path / "events.jsonl", seed, seen, width, warm_budget)
            if checked is None:
                pending[key] = "no done event"
                continue
            vals, tail = checked
            scores, lengths = _read_scores(path / "val_scores.csv", val)
            if frames is None:
                frames = lengths
            np.testing.assert_array_equal(frames, lengths)
            stats = val.evaluate(scores)
            check_metrics(path, vals[stop], stats)
            ckpt = path / "final.pt"
            ckpt_hash = None
            if ckpt.is_file():
                checkpoint = torch.load(ckpt, map_location="cpu", weights_only=True)
                check_fields(path, checkpoint, dict(config=cfg, step=stop))
                check_metrics(path, checkpoint["val"], stats)
                ckpt_hash = digest(ckpt)
            if name != BASE:
                check_sidecar(path / files[-1], name, seed, stats, results.get(f"{BASE}/{seed}"),
                              ref_hash, ckpt_hash, views)
            loss = val.losses(val.vector(scores), stats["beta"])
            losses[key] = loss
            results[key] = dict(**stats, **tail, steps=stop, views=views,
                                curve=[[v["views"], v["nll"]] for v in vals.values()],
                                checkpoint_sha256=ckpt_hash)
            if legacy:
                results[key]["nll_no_two"] = float(np.average(loss[keep], weights=val.weight[keep]))

    contrasts = {}
    for name, seeds in runs.items():
        if name == BASE:
            continue
        matched = [s for s in seeds if f"{name}/{s}" in results and f"{BASE}/{s}" in results]
        if not matched:
            continue
        keys = [f"{name}/{s}" for s in matched]
        refs = [f"{BASE}/{s}" for s in matched]
        delta = np.stack([losses[k] - losses[r] for k, r in zip(keys, refs)])
        series = {}
        metrics = ["nll", "last_quarter_loss", "whole_bins_loss"]
        if legacy:
            metrics.append("nll_no_two")
        for metric in metrics:
            left, right = (np.array([results[k][metric] for k in ks]) for ks in (keys, refs))
            series[metric] = dict(model=float(left.mean()), baseline=float(right.mean()),
                                  delta=float((left - right).mean()), by_seed=(left - right).tolist(),
                                  lower=int((left < right).sum()), higher=int((left > right).sum()))
        contrasts[name] = dict(seeds=matched, pending_seeds=sorted(set(seeds) - set(matched)),
                               **series, full=bootstrap(val, np.ones(len(val.y), bool), delta))
        if legacy:
            contrasts[name]["no_two"] = bootstrap(val, keep, delta)
    report = dict(split="val", baseline=BASE, coverage=val.coverage, config=common,
                  schedules=schedules, models=results, pending=pending, contrasts=contrasts,
                  notes=["All differences are model minus same-seed width96 warm A.",
                         "Training loss uses optimizer-step weighted logs. The 75% boundary bin is prorated.",
                         "whole_bins_loss drops the boundary bin. Training losses are uncalibrated.",
                         "95% intervals resample accounts 2000 times, seed 20261201, fixed calibration."])
    if legacy:
        report["no_two"] = dict(excluded=LEGACY_EXCLUDED, pairs=int(keep.sum()),
                                accounts=len(np.unique(val.account[keep])),
                                weight_share=float(val.weight[keep].sum() / val.weight.sum()))
        report["notes"].insert(3, "no_two retains original weights and full-validation beta, without refitting.")
    return report


def show(report):
    legacy = "no_two" in report
    print("warm/A · validation · Δ = pilot − matched width96 · lower is better")
    extra = f" {'NLL−2':>10}" if legacy else ""
    print(f"{'model/seed':<20} {'views':>7} {'val NLL':>10}{extra} {'train Q4':>10} {'whole Q4':>10}")
    for k, v in report["models"].items():
        extra = f" {v['nll_no_two']:>10.6f}" if legacy else ""
        print(f"{k:<20} {v['views']:>7} {v['nll']:>10.6f}{extra} "
              f"{v['last_quarter_loss']:>10.6f} {v['whole_bins_loss']:>10.6f}")
    for name, v in report["contrasts"].items():
        print(f"{name} seeds={v['seeds']} val={v['nll']['model']:.6f} vs {v['nll']['baseline']:.6f}")
        for field in (("full", "no_two", "last_quarter_loss") if legacy else ("full", "last_quarter_loss")):
            row = v[field]
            ci = " CI95 [" + ", ".join(f"{x:+.6f}" for x in row["ci95"]) + "]" if "ci95" in row else ""
            deltas = ", ".join(f"{x:+.6f}" for x in row["by_seed"])
            change = row["mean"] if "mean" in row else row["delta"]
            print(f"  {field} Δ {change:+.6f}{ci} · lower {row['lower']}/{len(v['seeds'])} · [{deltas}]")
    if legacy:
        print("NLL−2 excludes both charts with original weights and beta.")
    print("Train Q4 prorates one log bin.")
    print("pending:", ", ".join(report["pending"]) or "none")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    parser.add_argument("--output", type=Path, help="Optional JSON destination")
    args = parser.parse_args()
    result = summarize(result_directory(args), legacy=args.legacy)
    show(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        dump(args.output, result)
