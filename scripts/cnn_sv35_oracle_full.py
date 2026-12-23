"""Paired CNN M, Soft from 100k to 300k, matching the published M schedule."""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_train as run  # noqa: E402

job = run.job


def prepare(seed, regenerated):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    if regenerated:
        from scripts.cnn_sv35_seed_host import RegeneratedCache

        with patch.object(job.p4, "ChartCache", RegeneratedCache):
            return job.base.prepare(seed)
    return job.base.prepare(seed)


def load_warm(ctx, model, arm, folder, key):
    seed = ctx[-1]["seed"]
    n = job.base.schedules()[seed][0][0]
    warm = ctx[3][:n]
    expected = run.cfg_for(ctx, arm, "warm", warm, model, key, None)
    if arm == "bt":
        path = job.base.OUTPUT / str(seed) / "M" / "warm"
        expected["archive"] = job.train.digest(path / "final.pt")
    src = folder / "warm"
    if not job.check(src, expected):
        raise ValueError("Missing warm source")
    file = src / "final.pt"
    cp = torch.load(file, map_location="cpu", weights_only=True)
    model.load_state_dict(cp["model"], strict=True)
    if (
        cp["config"] != expected
        or job.rf.old.state_digest(model) != job.read(src / "result.json")["state"]
    ):
        raise ValueError("Warm checkpoint mismatch")
    return job.train.digest(file)


def params(ctx, model, folder, key):
    seed = ctx[-1]["seed"]
    src = load_warm(ctx, model, "soft", folder, key)
    tail = job.budget_plan(ctx, "replay")
    cfg = run.cfg_for(ctx, "soft", "joint", tail, model, key, src)
    scores, core, verified = run.targets()
    if verified != key:
        raise ValueError("Unexpected teacher")
    labeled = [run.relabel(t, "soft", scores, core) for t in tail]
    (n, start), (end, total) = job.base.schedules()[seed]
    if n + cfg["steps"] != end or start + cfg["pairs"] != total:
        raise ValueError("Wrong continuation length")
    return dict(
        cfg,
        stage="full",
        objective="soft",
        total_pairs=total,
        total_steps=end,
        actual_plan=job.train.plan_digest(labeled),
        continuation=job.train.digest(__file__),
    ), tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    folder = run.ROOT / str(args.seed) / "soft"
    dest = folder / "full"
    with job.lock(dest):
        ctx = prepare(args.seed, args.regenerated)
        model, _ = job.base.initialize(ctx, "M", "warm")
        scores, core, key = run.targets()
        cfg, tail = params(ctx, model, folder, key)
        plan = [run.relabel(item, "soft", scores, core) for item in tail]
        if job.train.plan_digest(plan) != cfg["actual_plan"]:
            raise ValueError("Wrong Soft labels")
        model.to(job.DEVICE)
        opt = job.train.optimizer_for(model, "joint")
        checks = [round(len(plan) * i / 4) for i in (1, 2, 3)]
        job.fit(ctx, model, opt, dest, cfg, plan, intermediate=checks)
        if not job.check(dest, cfg):
            raise ValueError("Incomplete training")
        print("Finished", args.seed, "soft full", cfg["total_pairs"], flush=True)


if __name__ == "__main__":
    main()
