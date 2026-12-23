"""Verify the adaptive seed-0 BT/Soft training traces locally, without inference.

All saved predictions, states and selection decisions are checked. Only the last
checkpoint contains AdamW moments; prior rates are reconstructed from the trace.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_adaptive as task  # noqa: E402
from scripts.cnn_sv35_seed_coverage import TrainingSet  # noqa: E402

job, run = task.job, task.run
ARMS = ("bt", "soft")
RATES = (1.0, 0.3, 0.09, 0.027, 0.01)
CHECK = 20000
FIXED = dict(
    seed=0,
    model="M",
    check=CHECK,
    warmup=180,
    rates=list(RATES),
    patience=3,
    delta=0.0002,
    metric="train_record_beta1",
)


def replay_policy(records):
    """Reconstruct the intended policy without calling the trainer's Policy class."""
    if not records:
        raise ValueError("Empty trace")
    reference, level, stale, stopped = records[0]["train"], 0, 0, False
    for i, row in enumerate(records):
        loss = row["train"]
        if stopped or not math.isfinite(loss) or loss < 0:
            raise ValueError("Invalid loss or updates after stop")
        if i:
            if row["rate"] != RATES[level]:
                raise ValueError("Incorrect rate before evaluation")
            if loss < reference - FIXED["delta"]:
                reference, stale = loss, 0
            else:
                stale += 1
                if stale == FIXED["patience"]:
                    if level == len(RATES) - 1:
                        stopped = True
                    else:
                        level, stale = level + 1, 0
                        if level == len(RATES) - 1:
                            reference = loss
        if row["policy"] != dict(
            reference=reference, level=level, stale=stale, stopped=stopped
        ):
            raise ValueError(f"Incorrect policy at check {i}")
    return stopped


def verify_end(trace, marker, digest, partial):
    rows = trace["records"]
    stopped = replay_policy(rows)
    if marker is None:
        if stopped or not partial:
            raise ValueError(
                "Missing completion marker. Fetch again or use --partial for active runs."
            )
        return False
    expected = dict(
        config=trace["config"],
        trace=digest,
        end=rows[-1],
        best=min(rows, key=lambda r: r["train"]),
    )
    if not stopped or marker != expected:
        raise ValueError("Incorrect stop or best-train marker")
    return True


def verify_draws(traces, original, teacher):
    """One deterministic raw stream with two labelings, including extended draws."""
    n = max(len(t["records"]) for t in traces.values())
    plan = original
    if (n + 4) * CHECK > 300000:
        plan = job.p4.training_plan(0, (n + 4) * CHECK)
        if job.train.plan_digest(plan[: len(original)]) != job.train.plan_digest(
            original
        ):
            raise ValueError("Extended plan changed the original samples")
    cumulative = np.cumsum([len(x[1]) for x in plan])
    start = 0
    for i in range(n):
        stop = int(np.searchsorted(cumulative, (i + 5) * CHECK)) + 1
        raw = plan[start:stop]
        prefix = job.train.plan_digest(plan[:stop])
        if i:
            raw_hash = job.train.plan_digest(raw)
            soft_hash = job.train.plan_digest(
                [run.relabel(x, "soft", *teacher[:2]) for x in raw]
            )
        for arm, t in traces.items():
            if i >= len(t["records"]):
                continue
            row = t["records"][i]
            if (row["step"], row["pairs"], row["prefix"]) != (
                stop,
                cumulative[stop - 1],
                prefix,
            ):
                raise ValueError(f"Incorrect schedule at {arm} check {i}")
            if i and (
                row["plan"] != raw_hash
                or row["actual"] != (soft_hash if arm == "soft" else raw_hash)
            ):
                raise ValueError(f"Changed samples or labels at {arm} check {i}")
        start = stop


def scores(path, ids, cache):
    df = pd.read_csv(path, float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True
    )
    np.testing.assert_array_equal(np.sort(df.index), np.sort(ids))
    np.testing.assert_array_equal(df.n_frames, [cache.frames[i] for i in df.index])
    if not np.isfinite(df.score).all():
        raise ValueError("Nonfinite chart scores")
    return df.score


def check_snapshot(path, cfg, row, ctx, model, data, warm):
    cache, val = ctx[:2]
    report = job.read(path / "result.json")
    if not warm:
        if (
            row["result"] != job.train.digest(path / "result.json")
            or set(report["files"])
            != {"train_scores.csv", "val_scores.csv", "final.pt"}
            or not job.check(path, cfg)
        ):
            raise ValueError(f"Invalid file hashes at {path}")
        cp = torch.load(path / "final.pt", weights_only=True, map_location="cpu")
        if cp["config"] != cfg or cp["step"] != row["step"]:
            raise ValueError(f"Checkpoint mismatch at {path}")
        model.load_state_dict(cp["model"], strict=True)
    # setup() already verified and loaded the warm state and file hashes.
    if (
        job.rf.old.state_digest(model) != report["state"]
        or report["state"] != row["state"]
        or model.od_slope.item() != report["od_slope"]
        or model.local.conv1.weight[:, 12:].count_nonzero()
        or any(not torch.isfinite(v).all() for v in model.parameters())
    ):
        raise ValueError(f"Model mismatch at {path}")
    train = (
        scores(path / "train_scores.csv", data.all_charts, cache)
        .loc[data.chart_ids]
        .to_numpy()
    )
    # Rebuild all hard labels independently from player records, including ties.
    f = data.full
    z = train[f.b] - train[f.a]
    loss = float(np.average(np.logaddexp(0.0, z) - f.y * z, weights=f.weight))
    np.testing.assert_allclose(loss, row["train"], atol=1e-11, rtol=0)
    pred = scores(path / "val_scores.csv", val.ids, cache).to_dict()
    for name, beta in (("val", None), ("unscaled", 1.0)):
        for k, v in val.evaluate(pred, beta=beta).items():
            np.testing.assert_allclose(v, report[name][k], atol=1e-9, rtol=0)


def verify_optimizer(path, trace, model):
    cfg = trace["config"]
    last = trace["records"][-1]
    cp = torch.load(path / "latest.pt", weights_only=True, map_location="cpu")
    if cp["config"] != cfg or cp["records"] != trace["records"]:
        raise ValueError("Inconsistent optimizer trace. Fetch a complete snapshot.")
    model.load_state_dict(cp["model"], strict=True)
    if job.rf.old.state_digest(model) != last["state"]:
        raise ValueError("Latest weights changed")
    opt = job.train.optimizer_for(model, "joint")
    keys = ("base_lr", "weight_decay", "betas", "eps", "amsgrad")
    expected = [tuple(g[k] for k in keys) for g in opt.param_groups]
    opt.load_state_dict(cp["optimizer"])
    updates = last["step"] - cfg["warm_steps"]
    factor = last["rate"] * min(1.0, updates / 180)
    if (
        [tuple(g[k] for k in keys) for g in opt.param_groups] != expected
        or any(g["lr"] != g["base_lr"] * factor for g in opt.param_groups)
        or set(opt.state) != {p for p in model.parameters() if p.requires_grad}
    ):
        raise ValueError("Wrong AdamW groups or rate")
    for p, s in opt.state.items():
        if (
            s["step"].item() != updates
            or any(
                s[k].shape != p.shape or not torch.isfinite(s[k]).all()
                for k in ("exp_avg", "exp_avg_sq")
            )
            or (s["exp_avg_sq"] < 0).any()
        ):
            raise ValueError("Invalid AdamW state")


def audit(partial=False):
    traces, complete = {}, {}
    for arm in ARMS:
        path = task.ROOT / arm / "adaptive"
        payload = (path / "trace.json").read_bytes()
        t = traces[arm] = json.loads(payload)
        end = path / "completed.json"
        marker = job.read(end) if end.exists() else None
        complete[arm] = verify_end(
            t, marker, hashlib.sha256(payload).hexdigest(), partial
        )
    ctx = job.base.prepare(0)
    teacher = run.targets()
    verify_draws(traces, ctx[3], teacher)
    data = TrainingSet(job.p4.load_records("train"))
    if ctx[1].split != "val" or len(ctx[1].y) != 117450 or len(data.full.y) != 4920549:
        raise ValueError("Incorrect cohort")
    for arm, t in traces.items():
        path = task.ROOT / arm / "adaptive"
        model, _ = job.base.initialize(ctx, "M", "warm")
        cfg = task.setup(ctx, model, arm, teacher[2])
        rows = t["records"]
        if (
            t["config"] != cfg
            or not FIXED.items() <= cfg.items()
            or cfg["start"] != rows[0]["state"]
            or model.arm != "M"
            or model.field != 1601
            or model.attention is not None
            or sum(p.numel() for p in model.parameters()) != 503490
        ):
            raise ValueError(f"Unexpected training setup for {arm}")
        verify_optimizer(path, t, model)
        model, _ = job.base.initialize(ctx, "M", "warm")
        task.full.load_warm(ctx, model, arm, path.parent, teacher[2])
        for i, row in enumerate(rows):
            source = path / f"step{row['step']}" if i else path.parent / "warm"
            check_snapshot(source, cfg, row, ctx, model, data, i == 0)
        print(
            "Verified",
            arm,
            "complete" if complete[arm] else "partial",
            len(rows) - 1,
            "checks",
            rows[-1]["pairs"],
            "pairs",
            f"train={rows[-1]['train']:.8f}",
            f"best={min(r['train'] for r in rows):.8f}",
            flush=True,
        )
    print(
        "Paired through",
        min(t["records"][-1]["pairs"] for t in traces.values()),
        "comparisons",
    )
    return traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partial", action="store_true", help="Also accept arms still training."
    )
    audit(parser.parse_args().partial)
