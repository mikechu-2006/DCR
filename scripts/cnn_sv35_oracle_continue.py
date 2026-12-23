"""Matched extra 50k maintaining the original Oracle target, to isolate the BT switch."""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_train as run  # noqa: E402

job = run.job


def params(ctx, model, arm, folder, key):
    warm, tail = run.plans(ctx)
    src = folder / "warm"
    cfg = run.cfg_for(ctx, arm, "warm", warm, model, key, None)
    if not job.check(src, cfg):
        raise ValueError("Bad source")
    cp = torch.load(src / "final.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(cp["model"])
    if (
        cp["config"] != cfg
        or job.rf.old.state_digest(model) != job.read(src / "result.json")["state"]
    ):
        raise ValueError("Mismatched start")
    original = run.cfg_for(
        ctx, arm, "joint", tail, model, key, job.train.digest(src / "final.pt")
    )
    if not job.check(folder / "joint", original):
        raise ValueError("Missing paired hard tail")
    return dict(
        original,
        stage="continue",
        objective=arm,
        mse_scale=run.MSE_SCALE if arm == "mse" else None,
        continuation=job.train.digest(__file__),
    ), tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("arm", choices=("soft", "mse"))
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    folder = run.ROOT / str(args.seed) / args.arm
    dest = folder / "continue"
    with job.lock(dest):
        if args.regenerated:
            from scripts.cnn_sv35_seed_host import RegeneratedCache

            with patch.object(job.p4, "ChartCache", RegeneratedCache):
                ctx = job.base.prepare(args.seed)
        else:
            ctx = job.base.prepare(args.seed)
        model, _ = job.base.initialize(ctx, "M", "warm")
        scores, core, key = run.targets()
        cfg, tail = params(ctx, model, args.arm, folder, key)
        plan = [run.relabel(item, args.arm, scores, core) for item in tail]
        model.to(job.DEVICE)
        opt = job.train.optimizer_for(model, "joint")
        with patch.object(
            job.train,
            "train_step",
            run.mse_step if args.arm == "mse" else job.train.train_step,
        ):
            job.fit(ctx, model, opt, dest, cfg, plan, intermediate=(len(plan) // 2,))
        if not job.check(dest, cfg):
            raise ValueError("Missing continuation")
        print("Finished", args.seed, args.arm, "continue", flush=True)


if __name__ == "__main__":
    main()
