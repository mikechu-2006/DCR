"""Single-seed M, no fixed horizon. The full hard train objective drives plateau decisions."""

import argparse
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_full as full  # noqa: E402

run, job = full.run, full.job
SEED = 0
CHECK = 20000
WARMUP = 180
RATES = (1.0, 0.3, 0.09, 0.027, 0.01)
PATIENCE = 3
DELTA = 0.0002
ROOT = run.ROOT / str(SEED)


@dataclass
class Policy:
    reference: float
    level: int = 0
    stale: int = 0
    stopped: bool = False

    @property
    def rate(self):
        return RATES[self.level]

    def observe(self, train_nll):
        """Use the same global reference across drops. Check local progress at the floor too."""
        if self.stopped or not math.isfinite(train_nll):
            raise ValueError("Invalid observation")
        if train_nll < self.reference - DELTA:
            self.reference = train_nll
            self.stale = 0
            return
        self.stale += 1
        if self.stale == PATIENCE:
            if self.level == len(RATES) - 1:
                self.stopped = True
            else:
                self.level += 1
                self.stale = 0
                if self.level == len(RATES) - 1:
                    self.reference = train_nll


def setup(ctx, model, arm, key):
    folder = ROOT / arm
    parent = full.load_warm(ctx, model, arm, folder, key)
    warm, pairs = job.base.schedules()[SEED][0]
    if ctx[-1]["seed"] != SEED or sum(len(x[1]) for x in ctx[3][:warm]) != pairs:
        raise ValueError("Unpaired schedule")
    return dict(
        seed=SEED,
        model="M",
        arm=arm,
        teacher=key if arm == "soft" else None,
        parent=parent,
        start=job.rf.old.state_digest(model),
        warm_steps=warm,
        warm_pairs=pairs,
        schedule=ctx[-1]["schedule_sha256"],
        protocol=ctx[-1]["protocol_sha256"],
        check=CHECK,
        warmup=WARMUP,
        rates=list(RATES),
        patience=PATIENCE,
        delta=DELTA,
        metric="train_record_beta1",
        script=job.train.digest(__file__),
        full=job.train.digest(full.__file__),
        base=job.train.digest(run.__file__),
        trainer=job.train.digest(job.__file__),
    )


def block(plan, step, pairs):
    """Extend the deterministic stream as needed. Never replay updates or truncate a batch."""
    target = (pairs // CHECK + 1) * CHECK
    if (
        len(plan) - step < CHECK // 60 + 1
        or sum(len(t[1]) for t in plan[step:]) < target - pairs
    ):
        revised = job.p4.training_plan(SEED, target + 300000)
        if job.train.plan_digest(revised[: len(plan)]) != job.train.plan_digest(plan):
            raise ValueError("Changed sampler prefix")
        plan = revised
    start = step
    while pairs < target:
        pairs += len(plan[step][1])
        step += 1
    return plan, plan[start:step], step, pairs


def train_loss(data, path):
    ids, a, b, y, w = data
    predictions = pd.read_csv(path / "train_scores.csv", float_precision="round_trip")
    x = (
        predictions.set_index("beatmap_id", verify_integrity=True)
        .score.loc[ids]
        .to_numpy()
    )
    z = x[b] - x[a]
    loss = float(np.average(np.logaddexp(0, z) - y * z, weights=w))
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite full train NLL")
    return loss


def lr_at(update, rate):
    return rate * min(1.0, update / WARMUP)


def advance(model, opt, cache, items, first, factor):
    norms, losses = [], []
    model.train()
    for i, item in enumerate(items, first):
        for group in opt.param_groups:
            group["lr"] = lr_at(i, factor) * group["base_lr"]
        loss, norm = job.train.train_step(
            model, opt, cache, item, job.DEVICE, job.rf.MAX_FRAMES
        )
        if not math.isfinite(loss + norm):
            raise FloatingPointError(i)
        norms.append(norm)
        losses.append(loss)
        if i % 200 == 0:
            print("Update", i, "rate", factor, "batch_loss", round(loss, 6), flush=True)
    return dict(
        clip=float(np.mean(np.array(norms) > 1)),
        mean_norm=float(np.mean(norms)),
        sampled_loss=float(np.mean(losses)),
    )


def persist(path, cfg, model, opt, records):
    job.train.save_file(
        path / "latest.pt",
        lambda p: torch.save(
            dict(
                config=cfg,
                records=records,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
            ),
            p,
        ),
    )
    job.train.dump(path / "trace.json", dict(config=cfg, records=records))


def resume(path, cfg, model, opt, records):
    latest = path / "latest.pt"
    if not latest.exists():
        return records
    cp = torch.load(latest, weights_only=True, map_location="cpu")
    if cp["config"] != cfg or cp["records"][0] != records[0]:
        raise ValueError("Resume config or starting loss changed")
    records = cp["records"]
    last = records[-1]
    model.load_state_dict(cp["model"])
    opt.load_state_dict(cp["optimizer"])
    if job.rf.old.state_digest(model) != last["state"] or {
        int(t["step"].item()) for t in opt.state.values()
    } != {last["step"] - cfg["warm_steps"]}:
        raise ValueError("Inconsistent optimizer or checkpoint")
    job.train.dump(path / "trace.json", dict(config=cfg, records=records))
    return records


def train(ctx, model, arm, path):
    scores, core, key = run.targets()
    cfg = setup(ctx, model, arm, key)
    model.to(job.DEVICE)
    opt = job.train.optimizer_for(model, "joint")
    data = run.teacher.data()
    plan = ctx[3]
    warm = ROOT / arm / "warm"
    initial = train_loss(data, warm)
    start = dict(
        step=cfg["warm_steps"],
        pairs=cfg["warm_pairs"],
        state=cfg["start"],
        train=initial,
        policy=asdict(Policy(initial)),
        prefix=job.train.plan_digest(plan[: cfg["warm_steps"]]),
    )
    records = resume(path, cfg, model, opt, [start])
    last = records[-1]
    step, pairs = last["step"], last["pairs"]
    if step > len(plan):
        plan = job.p4.training_plan(SEED, pairs + 300000)
    if (
        job.train.plan_digest(plan[:step]) != last["prefix"]
        or sum(len(x[1]) for x in plan[:step]) != pairs
    ):
        raise ValueError("Resume plan mismatch")
    policy = Policy(**last["policy"])
    print("Start", arm, job.runtime(), pairs, initial, flush=True)
    while not policy.stopped:
        begin = time.monotonic()
        first = step - cfg["warm_steps"] + 1
        plan, raw, step, pairs = block(plan, step, pairs)
        items = [run.relabel(x, arm, scores, core) for x in raw]
        rate = policy.rate
        stats = advance(model, opt, ctx[0], items, first, rate)
        dest = path / f"step{step}"
        files, report = job.snapshot(ctx, model, dest)
        loss = train_loss(data, dest)
        policy.observe(loss)
        job.train.save_file(
            dest / "final.pt",
            lambda p: torch.save(
                dict(config=cfg, step=step, model=model.state_dict()), p
            ),
        )
        files["final.pt"] = job.train.digest(dest / "final.pt")
        job.train.dump(dest / "result.json", dict(config=cfg, files=files, **report))
        record = dict(
            step=step,
            pairs=pairs,
            train=loss,
            rate=rate,
            state=report["state"],
            policy=asdict(policy),
            seconds=time.monotonic() - begin,
            plan=job.train.plan_digest(raw),
            actual=job.train.plan_digest(items),
            prefix=job.train.plan_digest(plan[:step]),
            result=job.train.digest(dest / "result.json"),
            **stats,
        )
        records.append(record)
        persist(path, cfg, model, opt, records)
        print(
            "Check",
            arm,
            step,
            pairs,
            "train",
            round(loss, 7),
            "raw_val",
            round(report["unscaled"]["nll"], 7),
            "rate",
            rate,
            "next",
            policy.rate,
            "stale",
            policy.stale,
            "seconds",
            round(record["seconds"], 1),
            flush=True,
        )
    job.train.dump(
        path / "completed.json",
        dict(
            config=cfg,
            end=records[-1],
            best=min(records, key=lambda r: r["train"]),
            trace=job.train.digest(path / "trace.json"),
        ),
    )
    print("Finished", arm, "plateau", pairs, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["soft", "bt"])
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    dest = ROOT / args.arm / "adaptive"
    with job.lock(dest):
        context = full.prepare(SEED, args.regenerated)
        network, _ = job.base.initialize(context, "M", "warm")
        train(context, network, args.arm, dest)
