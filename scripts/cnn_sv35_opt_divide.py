"""Train k independent H60s on a partition of the same two-stage seed-0 plan."""

import argparse
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_opt_short as short  # noqa: E402

job, split, tail = short.job, short.split, short.opt.tail
ROOT = job.ROOT / "divide"
POWERS = {"fixed": 0.0, "sqrt": 0.5, "moderate": 0.25}


def directory(k, rule):
    return ROOT / (str(k) if rule == "fixed" else f"{rule}_{k}")


def scale(k, rule):
    return k ** POWERS[rule]


def rate(stage, i, n, k, rule):
    original = (
        tail.lr.original(i, n) if stage == "warm" else tail.rate("joint", "lower", i, n)
    )
    return original * scale(k, rule)


def partition(ctx, k):
    if k not in (1, 3, 9, 27) or ctx[-1]["seed"] != 0:
        raise ValueError("Only the prespecified seed-0 splits")
    (pivot, _), (end, total) = job.base.schedules()[0]
    plan = ctx[3]
    if (
        len(plan) != end
        or sum(len(x[1]) for x in plan) != total
        or job.train.plan_digest(plan) != job.p4.manifest()["plans"]["0"]["sha256"]
    ):
        raise ValueError("Wrong parent plan")
    stages = []
    for items in (plan[:pivot], plan[pivot:]):
        parts = [items[i::k] for i in range(k)]
        restored = [parts[i % k][i // k] for i in range(len(items))]
        if (
            not all(parts)
            or sum(map(len, parts)) != len(items)
            or job.train.plan_digest(restored) != job.train.plan_digest(items)
        ):
            raise ValueError("Lost training items")
        stages.append(parts)
    return list(zip(*stages, strict=True))


def config(ctx, k, member, stage, model, plan, source, rule="fixed"):
    return dict(
        short.config(ctx, member, stage, model, plan, source),
        members=k,
        lr_scale=scale(k, rule),
        rule=rule,
        partition_script=job.train.digest(__file__),
    )


def fit(ctx, model, optimizer, path, cfg, plan):
    """Log pre-clip norms and applied rates, preserving the exact restart prefix."""
    n = cfg["steps"]
    stage = cfg["stage"]
    k, rule = cfg["members"], cfg["rule"]
    original = job.train.train_step
    trace = path / "updates.csv"
    if job.check(path, cfg):
        if job.read(path / "diagnostic.json")["updates"] != job.train.digest(trace):
            raise ValueError("Missing or changed trace")
        return
    offset = 0
    if (path / "latest.pt").is_file():
        state = torch.load(path / "latest.pt", map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Incompatible restart")
        offset = state["step"]
    completed = trace.read_text().splitlines()[:offset] if offset else []
    if len(completed) != offset:
        raise ValueError("Incomplete trace for restart")
    with trace.open("w") as stream:
        for row in completed:
            print(row, file=stream)
        step = offset

        def record(*args):
            nonlocal step
            loss, norm = original(*args)
            step += 1
            mult = rate(stage, step - 1, n, k, rule)
            if not all(
                math.isclose(g["lr"], mult * g["base_lr"])
                for g in optimizer.param_groups
            ):
                raise ValueError("Learning-rate mismatch")
            print(step, mult, loss, norm, sep=",", file=stream, flush=True)
            return loss, norm

        with (
            patch.object(
                job.train, "multiplier", lambda i, size: rate(stage, i, size, k, rule)
            ),
            patch.object(job.train, "train_step", record),
        ):
            job.fit(
                ctx, model, optimizer, path, cfg, plan, include_train=stage == "joint"
            )
        if step != n:
            raise ValueError("Missing optimizer step")
    job.train.dump(
        path / "diagnostic.json",
        dict(
            updates=job.train.digest(trace),
            result=job.train.digest(path / "result.json"),
        ),
    )


def run(ctx, k, member, stages, rule="fixed"):
    folder = directory(k, rule) / str(member)
    with job.lock(folder):
        model = source = None
        for stage, plan in zip(("warm", "joint"), stages, strict=True):
            path = folder / stage
            path.mkdir(parents=True, exist_ok=True)
            model = split.stage_model(ctx, member, stage, model)
            cfg = config(ctx, k, member, stage, model, plan, source, rule)
            model.to(job.DEVICE)
            optimizer = job.train.optimizer_for(model, stage)
            fit(ctx, model, optimizer, path, cfg, plan)
            if not job.check(path, cfg):
                raise ValueError("Partial result")
            cp = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(cp["model"])
            if (
                cp["config"] != cfg
                or job.rf.old.state_digest(model)
                != job.read(path / "result.json")["state"]
            ):
                raise ValueError("Corrupt result")
            source = job.train.digest(path / "final.pt")
            del optimizer
            model.cpu()
        print("Finished member", k, member, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k", type=int, choices=(3, 9, 27))
    parser.add_argument("members", type=int, nargs="+")
    parser.add_argument("--regenerated", action="store_true")
    parser.add_argument("--rule", choices=POWERS, default="fixed")
    args = parser.parse_args()
    if (
        min(args.members) < 0
        or max(args.members) >= args.k
        or len(set(args.members)) != len(args.members)
    ):
        parser.error("Member indices must be distinct and in range")
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    if args.regenerated:
        from scripts.cnn_sv35_seed_host import RegeneratedCache

        with patch.object(job.p4, "ChartCache", RegeneratedCache):
            ctx = job.base.prepare(0)
    else:
        ctx = job.base.prepare(0)
    plans = partition(ctx, args.k)
    for i in args.members:
        run(ctx, args.k, i, plans[i], args.rule)


if __name__ == "__main__":
    main()
