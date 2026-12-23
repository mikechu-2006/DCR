"""Nine 100k H60 members on all three existing 300k SV35 training plans."""

import argparse
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_opt_divide as divide  # noqa: E402

job = divide.job
ROOT = job.ROOT / "nine"
RULES = ("fixed", "sqrt")


def plans(ctx):
    parent = ctx[-1]["seed"]
    meta = job.p4.manifest()["plans"][str(parent)]
    if ctx[-1]["schedule_sha256"] != meta["sha256"]:
        raise ValueError("Parent digest mismatch")
    parts = [divide.split.plans(ctx, slot) for slot in range(3)]
    original = ctx[3]
    pivot = meta["warm"][0]
    for stage, batches in enumerate((original[:pivot], original[pivot:])):
        if sum(len(pair[stage]) for pair in parts) != len(batches):
            raise ValueError("Unexpected stage length")
        restored = [parts[i % 3][stage][i // 3] for i in range(len(batches))]
        if job.train.plan_digest(batches) != job.train.plan_digest(restored):
            raise ValueError("Stage changed after reassembly")
    return parts


def directory(member, rule):
    if not 0 <= member < 9 or rule not in RULES:
        raise ValueError((member, rule))
    if member < 3:
        base = divide.short.ROOT if rule == "fixed" else divide.directory(3, rule)
        return base / str(member)
    return ROOT / rule / str(member)


def config(ctx, member, stage, model, plan, source, rule):
    if ctx[-1]["seed"] != member // 3:
        raise ValueError("Seed and parent disagree")
    if member < 3 and rule == "fixed":
        return divide.short.config(ctx, member, stage, model, plan, source)
    cfg = divide.config(ctx, 3, member, stage, model, plan, source, rule)
    if member >= 3:
        cfg.update(slot=member % 3, nine_script=job.train.digest(__file__))
    return cfg


def run(ctx, member, stages, rule):
    if member < 3:
        raise ValueError("Parent 0 is frozen")
    folder = directory(member, rule)
    with job.lock(folder):
        model = source = None
        for stage, plan in zip(("warm", "joint"), stages, strict=True):
            path = folder / stage
            path.mkdir(parents=True, exist_ok=True)
            model = divide.split.stage_model(ctx, member, stage, model)
            cfg = config(ctx, member, stage, model, plan, source, rule)
            model.to(job.DEVICE)
            optimizer = job.train.optimizer_for(model, stage)
            divide.fit(ctx, model, optimizer, path, cfg, plan)
            if not job.check(path, cfg):
                raise ValueError(f"Incomplete {path}")
            cp = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(cp["model"])
            if (
                cp["config"] != cfg
                or job.rf.old.state_digest(model)
                != job.read(path / "result.json")["state"]
            ):
                raise ValueError(f"Corrupt checkpoint {path}")
            source = job.train.digest(path / "final.pt")
            del optimizer
            model.cpu()
    print("Finished", rule, member, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("member", type=int, choices=range(3, 9))
    parser.add_argument("rule", choices=RULES)
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    parent, slot = divmod(args.member, 3)
    ctx = job.base.prepare(parent)
    run(ctx, args.member, plans(ctx)[slot], args.rule)


if __name__ == "__main__":
    main()
