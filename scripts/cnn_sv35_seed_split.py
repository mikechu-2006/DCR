"""Split one 300k H60 plan into three disjoint, independently trained short runs."""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_train as job  # noqa: E402

ROOT = job.ROOT / "split"
MEMBERS = (0, 1, 2)


def partition(plan, warm, member):
    """Keep complete batches, their original order and their training stage."""
    if member not in MEMBERS or not len(MEMBERS) <= warm <= len(plan) - len(MEMBERS):
        raise ValueError((member, warm, len(plan)))
    return plan[member:warm:3], plan[warm + member :: 3]


def plans(ctx, member):
    parent = ctx[-1]["seed"]
    (warm, _), (total, views) = job.base.schedules()[parent]
    schedule = ctx[3]
    if (
        len(schedule) != total
        or sum(len(x[1]) for x in schedule) != views
        or job.train.plan_digest(schedule) != ctx[-1]["schedule_sha256"]
    ):
        raise ValueError("Bad reference schedule")
    return partition(schedule, warm, member)


def stage_model(ctx, member, stage, warm_model=None):
    if stage == "warm" and warm_model is None:
        return job.base.NoSV("S", member, ctx[-2])
    if stage != "joint" or warm_model is None:
        raise ValueError("Joint H60 needs the short run's own CNN")
    model = job.base.NoSV("H60", member, ctx[-2])
    model.local.load_state_dict(warm_model.local.state_dict())
    with torch.no_grad():
        model.od_slope.copy_(warm_model.od_slope)
    return model


def config(ctx, member, stage, model, plan, source):
    common = ctx[-1]
    return dict(
        parent=common["seed"],
        seed=member,
        arm=model.arm,
        stage=stage,
        start=job.rf.old.state_digest(model),
        warm_checkpoint=source,
        reference_plan=common["schedule_sha256"],
        protocol=common["protocol_sha256"],
        stats=common["stats_sha256"],
        sources=common["sources"],
        trainer=job.train.digest(job.__file__),
        script=job.train.digest(__file__),
        schedule=job.train.plan_digest(plan),
        steps=len(plan),
        pairs=sum(len(x[1]) for x in plan),
        parameters=sum(p.numel() for p in model.parameters()),
    )


def run(ctx, member, folder):
    model = source = None
    for stage, plan in zip(("warm", "joint"), plans(ctx, member), strict=True):
        path = folder / stage
        path.mkdir(exist_ok=True, parents=True)
        model = stage_model(ctx, member, stage, model)
        cfg = config(ctx, member, stage, model, plan, source)
        print(stage, member, cfg["steps"], cfg["pairs"], flush=True)
        model.to(job.DEVICE)
        opt = job.train.optimizer_for(model, stage)
        job.fit(ctx, model, opt, path, cfg, plan, include_train=stage == "joint")
        if not job.check(path, cfg):
            raise ValueError("Missing trained model")
        cp = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(cp["model"])
        if (
            cp["config"] != cfg
            or job.rf.old.state_digest(model) != job.read(path / "result.json")["state"]
        ):
            raise ValueError("Incorrect final model")
        source = job.train.digest(path / "final.pt")
        del opt
        model.cpu()
    print("Finished split", ctx[-1]["seed"], member, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=int, choices=MEMBERS)
    parser.add_argument("member", type=int, choices=MEMBERS)
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    folder = ROOT / str(args.parent) / str(args.member)
    with job.lock(folder):
        if args.regenerated:
            from scripts.cnn_sv35_seed_host import RegeneratedCache

            with patch.object(job.p4, "ChartCache", RegeneratedCache):
                ctx = job.base.prepare(args.parent)
        else:
            ctx = job.base.prepare(args.parent)
        run(ctx, args.member, folder)


if __name__ == "__main__":
    main()
