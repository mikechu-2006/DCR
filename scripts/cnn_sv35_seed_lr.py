"""Learning-rate interventions on the exact 100k and 300k H60 starts."""

import argparse
from functools import partial
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_train as job  # noqa: E402

ROOT = job.ROOT / "lr"
SCALED = {"half": 0.5, "double": 2.0}
FIXED = {"cold": 0.03, "hot": 0.3}
ARMS = tuple(SCALED) + ("anneal",) + tuple(FIXED)
original = job.train.multiplier


def rate(arm, step, n):
    if n < 2 or not 0 <= step < n:
        raise ValueError("Invalid update")
    if arm in SCALED:
        return original(step, n) * SCALED[arm]
    if arm in FIXED:
        return FIXED[arm]
    if arm == "anneal":
        return 0.1 + 0.09 * math.cos(math.pi * step / (n - 1))
    raise ValueError(arm)


def prepare(ctx, arm, device):
    seed = ctx[-1]["seed"]
    if arm in SCALED:
        model, cfg = job.base.initialize(ctx, "H60", "joint")
        source = dict(
            checkpoint=cfg["warm_sha256"],
            start=job.rf.old.state_digest(model),
            seed=seed,
            source=cfg["schedule_sha256"],
            views=job.base.schedules()[seed][0][1],
        )
        model.to(device)
        opt = job.train.optimizer_for(model, "joint")
        plan = job.budget_plan(ctx, "replay")
    else:
        model, opt, source = job.load_start(ctx, device)
        plan = job.budget_plan(ctx, "fresh")
    n = len(plan)
    schedule = partial(rate, arm)
    cfg = dict(
        source,
        arm=arm,
        steps=n,
        additional=sum(len(item[1]) for item in plan),
        sha=job.train.plan_digest(plan),
        script=job.train.digest(__file__),
        trainer=job.train.digest(job.__file__),
        intermediate=[round(n * i / 4) for i in (1, 2, 3)],
        average_multiplier=sum(schedule(i, n) for i in range(n)) / n,
        last_multiplier=schedule(n - 1, n),
    )
    return model, opt, plan, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    folder = ROOT / str(args.seed) / args.arm
    with job.lock(folder):
        if args.regenerated:
            from scripts.cnn_sv35_seed_host import RegeneratedCache

            with patch.object(job.p4, "ChartCache", RegeneratedCache):
                ctx = job.base.prepare(args.seed)
        else:
            ctx = job.base.prepare(args.seed)
        model, opt, plan, cfg = prepare(ctx, args.arm, job.DEVICE)
        print(cfg, flush=True)
        with patch.object(job.train, "multiplier", partial(rate, args.arm)):
            job.fit(
                ctx, model, opt, folder, cfg, plan, intermediate=cfg["intermediate"]
            )


if __name__ == "__main__":
    main()
