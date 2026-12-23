"""Match the original H60 cosine endpoints, warmup, and sum of rates with a line."""

import argparse
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_train as job  # noqa: E402

original = job.train.multiplier
ROOT = job.ROOT / "linear"


def rate(step, n):
    warm = max(1, round(n * 0.05))
    if step < warm:
        return original(step, n)
    return 1.0 - 0.9 * (step + 1 - warm) / (n - warm)


def setup(ctx):
    model, old = job.base.initialize(ctx, "H60", "joint")
    plan = job.budget_plan(ctx, "replay")
    n = len(plan)
    area = math.fsum(rate(i, n) for i in range(n))
    if not math.isclose(area, math.fsum(original(i, n) for i in range(n)), abs_tol=1e-9):
        raise ValueError("Learning rate sum mismatch")
    cfg = dict(
        arm="linear",
        seed=old["seed"],
        steps=n,
        comparisons=sum(len(item[1]) for item in plan),
        start=job.rf.old.state_digest(model),
        warm=old["warm_sha256"],
        sha=job.train.plan_digest(plan),
        mean_multiplier=area / n,
        script=job.train.digest(__file__),
        trainer=job.train.digest(job.__file__),
        intermediate=[round(n * i / 4) for i in (1, 2, 3)],
    )
    return model, plan, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=range(3))
    s = parser.parse_args().seed
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 6.6 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    ctx = job.base.prepare(s)
    folder = ROOT / str(s)
    with job.lock(folder):
        model, plan, cfg = setup(ctx)
        model.to(job.DEVICE)
        opt = job.train.optimizer_for(model, "joint")
        with patch.object(job.train, "multiplier", rate):
            job.fit(
                ctx, model, opt, folder, cfg, plan, intermediate=cfg["intermediate"]
            )


if __name__ == "__main__":
    main()
