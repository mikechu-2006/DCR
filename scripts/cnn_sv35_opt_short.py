"""Matched split control for the new 1% terminal rate, using parent plan 0."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_split as split, cnn_sv35_opt_train as opt  # noqa: E402

job = split.job
ROOT = opt.ROOT / "short"


def config(ctx, member, stage, model, plan, source):
    return dict(
        split.config(ctx, member, stage, model, plan, source),
        terminal=0.01 if stage == "joint" else 0.1,
        override=job.train.digest(__file__),
        schedule_code=job.train.digest(opt.tail.__file__),
    )


def run(ctx, member, dest):
    model = source = None
    for stage, plan in zip(("warm", "joint"), split.plans(ctx, member), strict=True):
        path = dest / stage
        path.mkdir(exist_ok=True, parents=True)
        model = split.stage_model(ctx, member, stage, model)
        cfg = config(ctx, member, stage, model, plan, source)
        model.to(job.DEVICE)
        optimizer = job.train.optimizer_for(model, stage)
        rate = (
            opt.tail.lr.original
            if stage == "warm"
            else lambda i, n: opt.tail.rate("joint", "lower", i, n)
        )
        with patch.object(job.train, "multiplier", rate):
            job.fit(
                ctx, model, optimizer, path, cfg, plan, include_train=stage == "joint"
            )
        if not job.check(path, cfg):
            raise ValueError("Incomplete split")
        cp = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(cp["model"])
        if (
            cp["config"] != cfg
            or job.rf.old.state_digest(model) != job.read(path / "result.json")["state"]
        ):
            raise ValueError("Bad split checkpoint")
        source = job.train.digest(path / "final.pt")
        del optimizer
        model.cpu()
    print("Finished short", member, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    ctx = job.base.prepare(0)
    for member in split.MEMBERS:
        with job.lock(ROOT / str(member)):
            run(ctx, member, ROOT / str(member))
