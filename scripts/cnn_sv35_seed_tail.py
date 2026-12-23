"""H60 paired terminal-rate experiments with a common three-quarter checkpoint."""

import argparse
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_lr as lr  # noqa: E402

job = lr.job
ROOT = job.ROOT / "tail"
FLOORS = {"joint": 0.1, "extension": 0.01}
BRANCHES = ("reference", "lower")


def cut(n):
    return round(0.75 * n)


def rate(stage, arm, i, n):
    """Zero-based index on the entire 200k stage. Match both value and slope at fork."""
    if stage not in FLOORS or arm not in BRANCHES or not 0 <= i < n:
        raise ValueError((stage, arm, i, n))
    ref = lr.original(i, n) if stage == "joint" else lr.rate("anneal", i, n)
    if i < cut(n) or arm == "reference":
        return ref
    u = (i + 1 - cut(n)) / (n - cut(n))
    return ref - 0.9 * FLOORS[stage] * (1 - math.cos(math.pi * u)) / 2


def prepare(ctx, stage, device):
    if stage == "joint":
        model, old = job.base.initialize(ctx, "H60", "joint")
        start = dict(
            parent=old["warm_sha256"],
            start=job.rf.old.state_digest(model),
            origin_steps=0,
        )
        model.to(device)
        opt = job.train.optimizer_for(model, "joint")
        plan = job.budget_plan(ctx, "replay")
    elif stage == "extension":
        model, opt, source = job.load_start(ctx, device)
        start = dict(
            parent=source["latest"],
            start=source["start"],
            origin_steps=source["origin_steps"],
        )
        plan = job.budget_plan(ctx, "fresh")
    else:
        raise ValueError(stage)
    cfg = dict(
        **start,
        seed=ctx[-1]["seed"],
        stage=stage,
        schedule=ctx[-1]["schedule_sha256"],
        plan=job.train.plan_digest(plan),
        steps=len(plan),
        fork=cut(len(plan)),
        comparisons=sum(len(item[1]) for item in plan),
        trainer=job.train.digest(job.__file__),
        schedule_code=job.train.digest(lr.__file__),
        script=job.train.digest(__file__),
    )
    return model, opt, plan, cfg


def parameters(cfg, arm, plan, fork_sha=None):
    k, n = cfg["fork"], cfg["steps"]
    lo, hi = (0, k) if arm == "prefix" else (k, n)
    key = "reference" if arm == "prefix" else arm
    values = [rate(cfg["stage"], key, i, n) for i in range(lo, hi)]
    if (arm == "prefix") != (fork_sha is None):
        raise ValueError("Unexpected fork")
    return dict(
        **cfg,
        arm=arm,
        fork_sha=fork_sha,
        segment=job.train.plan_digest(plan[lo:hi]),
        count=hi - lo,
        first=values[0],
        last=values[-1],
        mean=math.fsum(values) / len(values),
    )


def load_fork(folder, cfg, model, opt):
    if not job.check(folder, cfg):
        raise ValueError("Prefix incomplete")
    path = folder / "latest.pt"
    cp = torch.load(path, map_location="cpu", weights_only=True)
    if cp["config"] != cfg or cp["step"] != cfg["fork"]:
        raise ValueError("Mismatched prefix")
    model.load_state_dict(cp["model"])
    opt.load_state_dict(cp["optimizer"])
    if (
        job.rf.old.state_digest(model) != job.read(folder / "result.json")["state"]
        or {int(v["step"].item()) for v in opt.state.values()}
        != {cfg["origin_steps"] + cfg["fork"]}
        or any(
            not math.isclose(g["lr"], cfg["last"] * g["base_lr"])
            for g in opt.param_groups
        )
    ):
        raise ValueError("Wrong prefix weights or optimizer state")
    return job.train.digest(path)


def run(ctx, stage, dest):
    for arm in ("prefix", *BRANCHES):
        (dest / arm).mkdir(parents=True, exist_ok=True)
    model, opt, plan, cfg = prepare(ctx, stage, job.DEVICE)
    n, k = cfg["steps"], cfg["fork"]
    prefix = parameters(cfg, "prefix", plan)
    with patch.object(
        job.train, "multiplier", lambda i, _: rate(stage, "reference", i, n)
    ):
        job.fit(ctx, model, opt, dest / "prefix", prefix, plan[:k])
    for arm in BRANCHES:
        sha = load_fork(dest / "prefix", prefix, model, opt)
        current = parameters(cfg, arm, plan, sha)
        with patch.object(
            job.train, "multiplier", lambda i, _, a=arm: rate(stage, a, i + k, n)
        ):
            job.fit(ctx, model, opt, dest / arm, current, plan[k:])
    print("Finished", stage, cfg["seed"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("stage", choices=FLOORS)
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    dest = ROOT / args.stage / str(args.seed)
    with job.lock(dest):
        if args.regenerated:
            from scripts.cnn_sv35_seed_host import RegeneratedCache

            with patch.object(job.p4, "ChartCache", RegeneratedCache):
                ctx = job.base.prepare(args.seed)
        else:
            ctx = job.base.prepare(args.seed)
        run(ctx, args.stage, dest)


if __name__ == "__main__":
    main()
