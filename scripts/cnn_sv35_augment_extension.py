"""Continue each HA seed on fresh draws, in matched 200k comparison stages."""
from __future__ import annotations

import argparse
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_augment_train as aug, cnn_sv35_seed_tail as tail

base, train, job, p4 = aug.base, aug.train, aug.job, aug.eq.p4
ROOT = aug.eq.OUTPUT / "extension"
POINTS = (2, 4, 5, 6, 8, 10, 12, 14, 15, 16, 18)
TARGETS = (50, 70, 90)
# Original H60 solo{0,1,2} restarts, from seedmerge/continue/*/result.json.
MATCHED = (
    "4a0efe2b4aaaf6d6b6e16840e7a19b74967c0c50e008c24d7a6feff839d30b36",
    "a5c3004c12cd53e39567e4db62c88a5cd595598830cd7678df26363c2da546db",
    "34b1d12147dadf97d27c2c3fbe292ef990bbb4b5aa8e5db951ae9e2519043b86",
)


def schedule(seed, target):
    if seed not in (0, 1, 2) or target not in TARGETS:
        raise ValueError("Unknown seed or budget")
    (cut, _), (end, _) = base.schedules()[seed]
    n = end - cut
    offset = end + n * TARGETS.index(target)
    full = p4.training_plan(seed, (target+10)*10000)
    if len(full) < offset+n or train.plan_digest(full[:end]) != p4.manifest()["plans"][str(seed)]["sha256"]:
        raise ValueError("Wrong 300k prefix")
    if train.plan_digest(full[end:end+n]) != MATCHED[seed]:
        raise ValueError("First extension differs from the paired H60 run")
    plan = full[offset:offset+n]
    before = sum(len(x[1]) for x in full[:offset])
    return plan, offset, before, train.plan_digest(full[:offset]), train.plan_digest(full[:offset+n])


def prepare(ctx, target):
    common = ctx[-1]
    seed = common["seed"]
    plan, offset, before, prefix, through = schedule(seed, target)
    n = len(plan)
    if target == 50:
        path = aug.eq.OUTPUT / "HA" / str(seed) / "joint"
    else:
        path = ROOT / str(target-20) / str(seed)
    row = job.read(path / "result.json")
    parent = row["config"]
    if (any(parent.get(k) != v for k, v in common.items() if k != "end_lr")
            or parent["arm"] != "H60" or parent["offset"] + parent["steps"] != offset
            or not job.check(path, parent)):
        raise ValueError(f"Inconsistent parent {path}")
    if target == 50:
        if parent["stage"] != "joint" or parent["plan"] != train.plan_digest(ctx[3][parent["offset"]:]):
            raise ValueError("Wrong HA start")
    elif (parent["target"] != target-20 or parent["total_views"] != before
          or parent["through"] != prefix or parent["recipe"] != "joint-lower-restart"):
        raise ValueError("Parent schedule or budget mismatch")
    ck = torch.load(path / "final.pt", weights_only=True, map_location="cpu")
    model = base.NoSV("H60", seed, ctx[-2])
    model.load_state_dict(ck["model"])
    initial = job.rf.old.state_digest(model)
    if ck["config"] != parent or initial != row["state"]:
        raise ValueError("Wrong starting weights")
    steps = [round(n*i/20) for i in POINTS]
    added = sum(len(x[1]) for x in plan)
    cfg = dict(common)
    cfg.update(arm="H60", stage="extension", target=target, parameters=sum(p.numel() for p in model.parameters()),
               recipe="joint-lower-restart", end_lr=.01, offset=offset, steps=n, views=added,
               total_views=before+added, plan=train.plan_digest(plan), prefix=prefix,
               through=through,
               parent=row["files"]["final.pt"], initial=initial, intermediate=steps,
               milestones={str(k): target-20+i for k, i in zip(steps, POINTS, strict=True)},
               script=train.digest(__file__), rates=train.digest(tail.__file__),
               reference=train.digest(tail.lr.__file__))
    return model, cfg, plan


def run(seed, target, archive):
    folder = ROOT / str(target) / str(seed)
    with job.lock(folder):
        ctx = aug.prepare("HA", seed, archive)
        model, cfg, plan = prepare(ctx, target)
        config = folder / "config.json"
        if config.exists() and job.read(config) != cfg:
            raise ValueError("Experiment identity changed")
        train.dump(config, cfg)
        if job.check(folder, cfg):
            print("Already verified", folder, flush=True)
            return
        model.to(job.DEVICE)
        optimizer = train.optimizer_for(model, "joint")
        if optimizer.state or job.rf.old.state_digest(model) != cfg["initial"]:
            raise ValueError("Invalid AdamW restart")
        snapshot = job.snapshot

        def measure(data, net, dest, include_train=True):
            if data[0].cache.step is not None:
                raise ValueError("Augmentation was left enabled for evaluation")
            i = len(plan) if dest == folder else int(dest.name.removeprefix("step"))
            views = cfg["total_views"] - sum(len(x[1]) for x in plan[i:])
            files, meta = snapshot(data, net, dest, include_train=include_train)
            meta["train_probe"] = job.rf.probe(net, data[0], data[3], job.DEVICE, cfg["offset"]+i, views)
            if dest != folder:
                path = dest / "snapshot.pt"
                train.save_file(path, lambda tmp: torch.save(
                    dict(model=net.state_dict(), step=i, config=cfg), tmp))
                files[path.name] = train.digest(path)
            print("Measure", i, views, meta["train_probe"]["loss"], meta["val"]["nll"], flush=True)
            return files, meta

        print("Starting HA", seed, target, cfg["offset"], cfg["steps"], cfg["views"], cfg["plan"], flush=True)
        with (patch.object(job, "snapshot", measure),
              patch.object(train, "multiplier", partial(tail.rate, "joint", "lower")),
              aug.views(ctx[0].cache, plan, cfg)):
            job.fit(ctx, model, optimizer, folder, cfg, plan, intermediate=cfg["intermediate"])
        if (not job.check(folder, cfg) or ctx[0].cache.step is not None
                or {int(v["step"].item()) for v in optimizer.state.values()} != {len(plan)}):
            raise ValueError("Incomplete continuation")
        print("Verified HA", seed, target, cfg["total_views"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("target", type=int, choices=TARGETS)
    parser.add_argument("--archive", type=Path, default=Path("events.npz"))
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1., 9 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    run(args.seed, args.target, args.archive)
