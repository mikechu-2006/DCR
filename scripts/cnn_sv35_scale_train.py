"""Match augmented MA at 300k for S (5.17 s) and L (60.01 s)."""
import argparse
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_augment_train as aug

job, train, base = aug.job, aug.train, aug.base
ROOT = aug.eq.OUTPUT / "readout"


def build(ctx, arm, stage, warm=None):
    seed = ctx[-1]["seed"]
    if arm not in ("S", "L") or stage not in ("warm", "joint") or (warm is None) != (stage == "warm"):
        raise ValueError("Expected a matched S or L continuation")
    cut = base.schedules()[seed][0][0]
    plan = ctx[3][:cut] if stage == "warm" else ctx[3][cut:]
    net = base.NoSV(arm, seed, ctx[-2])
    cfg = dict(ctx[-1], code=arm, arm=arm, stage=stage, steps=len(plan),
               offset=0 if stage == "warm" else cut, views=sum(len(x[1]) for x in plan),
               plan=train.plan_digest(plan), parameters=sum(p.numel() for p in net.parameters()),
               script=train.digest(__file__))
    cfg["total_views"] = cfg["views"] + (base.schedules()[seed][0][1] if stage == "joint" else 0)
    if warm is not None:
        path, expected = warm
        if expected["arm"] != arm or expected["seed"] != seed or not job.check(path, expected):
            raise ValueError("Incompatible pretraining")
        ck = torch.load(path / "final.pt", weights_only=True, map_location="cpu")
        if ck["config"] != expected:
            raise ValueError("Warm config changed")
        net.load_state_dict(ck["model"])
        cfg["warm"] = train.digest(path / "final.pt")
    cfg["initial"] = job.rf.old.state_digest(net)
    return net, cfg, plan


def run(arm, seed, archive):
    folder = ROOT / arm / str(seed)
    with job.lock(folder):
        ctx = aug.prepare("HA" if arm == "S" else "MA", seed, archive)
        warm = None
        if arm == "S":
            # HA has exactly S's architecture during its first 100k draws.
            _, start, _ = aug.build(ctx, "warm")
            warm = aug.eq.OUTPUT / "HA" / str(seed) / "warm", start
        for stage in (("joint",) if warm else ("warm", "joint")):
            dest = folder if stage == "joint" else folder / "warm"
            dest.mkdir(exist_ok=True)
            net, cfg, plan = build(ctx, arm, stage, warm)
            if not job.check(dest, cfg):
                train.dump(dest / "config.json", cfg)
                net.to(job.DEVICE)
                opt = train.optimizer_for(net, stage)
                print("Start", arm, seed, stage, cfg["views"], cfg["plan"], flush=True)
                with aug.views(ctx[0].cache, plan, cfg):
                    job.fit(ctx, net, opt, dest, cfg, plan, include_train=False)
                if {int(s["step"]) for s in opt.state.values()} != {len(plan)}:
                    raise ValueError("Incomplete stage")
                del opt
            if ctx[0].cache.step is not None or not job.check(dest, cfg):
                raise ValueError("Invalid final checkpoint")
            warm = dest, cfg
            del net
            print("Verified", arm, seed, stage, cfg["total_views"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("S", "L"))
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("--archive", type=Path, default=Path("events.npz"))
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1., 9 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    run(args.arm, args.seed, args.archive)
