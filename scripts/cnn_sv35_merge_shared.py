"""Validation-only paired restarts of models sharing the same S and attention start."""

import argparse
from contextlib import nullcontext
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_merge_train as m  # noqa: E402

ARMS = ("shared", "member")
ROOT = m.ROOT / "same"


def prepare(ctx, arm, s):
    if arm not in ARMS or ctx[-1]["seed"] != s:
        raise ValueError((arm, s))
    model, plan, cfg = m.prepare(ctx, "aligned", s)
    if arm == "member":
        key = m.SHARED[s][0]
        folder = m.job.ROOT / "factors" / key
        state = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)[
            "model"
        ]
        model.load_state_dict(state)
        cfg["source"] = {key: cfg["source"][key]}
        cfg["initial"] = m.rf.old.state_digest(model)
        if cfg["initial"] != m.job.read(folder / "result.json")["state"]:
            raise ValueError("Wrong single start")
    elif (
        cfg["initial"]
        != m.job.read(m.ROOT / "zero" / f"aligned{s}" / "result.json")["state"]
    ):
        raise ValueError("Wrong averaged start")
    cfg.update(arm=arm, secondary=m.train.digest(__file__))
    return model, plan, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(0, 1))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    s = args.seed
    folder = ROOT / (args.arm + str(s))
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    context = nullcontext()
    if args.regenerated:
        from scripts.cnn_sv35_seed_host import RegeneratedCache

        context = patch.object(m.job.p4, "ChartCache", RegeneratedCache)
    with context, m.job.lock(folder):
        ctx = m.base.prepare(s)
        model, plan, cfg = prepare(ctx, args.arm, s)
        model.to(m.job.DEVICE)
        optimizer = m.train.optimizer_for(model, "joint")
        with patch.object(
            m.train, "multiplier", partial(m.tail.rate, "joint", "lower")
        ):
            m.job.fit(
                ctx,
                model,
                optimizer,
                folder,
                cfg,
                plan,
                intermediate=cfg["intermediate"],
            )
        if not m.job.check(folder, cfg):
            raise ValueError("Missing final model")


if __name__ == "__main__":
    main()
