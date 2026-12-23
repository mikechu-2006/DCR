"""Hold original chart batches and targets fixed. Accumulate gradients before clipping."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_train as job, cnn_sv35_seed_sampling as sampling  # noqa: E402

ROOT = job.ROOT / "batch"
ARMS = {"large": (4, 1.0), "scaled": (4, 2.0), "balanced": (1, 1.0)}
single_step = job.train.train_step
multiplier = job.train.multiplier


class Deferred:
    """The outer update owns zeroing, clipping and stepping."""

    def zero_grad(self, set_to_none=True):
        pass

    def step(self):
        pass


def accumulated_step(model, optimizer, cache, items, device, max_frames):
    if len(items) == 1:
        return single_step(model, optimizer, cache, items[0], device, max_frames)
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    with patch.object(
        torch.nn.utils, "clip_grad_norm_", return_value=torch.tensor(0.0)
    ):
        for ids, a, b, y, w in items:
            total += single_step(
                model,
                Deferred(),
                cache,
                (ids, a, b, y, w / len(items)),
                device,
                max_frames,
            )[0]
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return total, norm.item()


def make_plan(ctx, arm):
    n, multiple = ARMS[arm]
    seed = ctx[-1]["seed"]
    batches = job.budget_plan(ctx, "replay")
    if arm == "balanced":
        batches = sampling.balanced_plan(
            job.p4.load_records("train"), seed, len(batches)
        )
    fields = dict(
        microbatches=len(batches),
        sha=job.train.plan_digest(batches),
        comparisons=sum(len(t[1]) for t in batches),
        accumulation=n,
        lr_scale=multiple,
    )
    packed = [batches[i : i + n] for i in range(0, len(batches), n)]
    return packed, fields


def setup(ctx, arm):
    model, old = job.base.initialize(ctx, "H60", "joint")
    plan, fields = make_plan(ctx, arm)
    cfg = dict(
        fields,
        arm=arm,
        seed=old["seed"],
        start=job.rf.old.state_digest(model),
        warm=old["warm_sha256"],
        steps=len(plan),
        script=job.train.digest(__file__),
        trainer=job.train.digest(job.__file__),
        sampler=job.train.digest(sampling.__file__),
        source=old["schedule_sha256"],
    )
    return model, plan, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 6.6 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    ctx = job.base.prepare(args.seed)
    dest = ROOT / str(args.seed) / args.arm
    with job.lock(dest):
        model, plan, cfg = setup(ctx, args.arm)
        model.to(job.DEVICE)
        opt = job.train.optimizer_for(model, "joint")
        stats = []

        def step(*args):
            loss, norm = accumulated_step(*args)
            stats.append(norm)
            return loss, norm

        def lr(i, n):
            return cfg["lr_scale"] * multiplier(i, n)

        with (
            patch.object(job.train, "train_step", step),
            patch.object(job.train, "multiplier", lr),
        ):
            job.fit(
                ctx, model, opt, dest, cfg, plan, intermediate=[round(len(plan) / 2)]
            )
        if len(stats) == len(plan):
            job.train.dump(
                dest / "clip.json",
                dict(
                    steps=len(stats),
                    clipped=int(sum(x > 1 for x in stats)),
                    median=float(np.median(stats)),
                    p90=float(np.quantile(stats, 0.9)),
                ),
            )


if __name__ == "__main__":
    main()
