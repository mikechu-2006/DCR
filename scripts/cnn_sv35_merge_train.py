"""Parameter averaging at H60 endpoints, followed by a matched AdamW restart."""

import argparse
from contextlib import nullcontext
from functools import partial
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_tail as tail  # noqa: E402

job = tail.job
base, train, rf = job.base, job.train, job.rf
ROOT = job.p4.RUN_DIR / "seedmerge"
SEEDS = (0, 1, 2)
ARMS = ("mean", "solo")
SHARED = (("0000", "0001", "order0"), ("1111", "1110", "order1"))


def averaged(model, states):
    """Average every learned parameter once, preserve identical persistent buffers."""
    if not states:
        raise ValueError("No sources")
    result = model.state_dict()
    parameters = set(dict(model.named_parameters()))
    for state in states:
        if state.keys() != result.keys():
            raise ValueError("Checkpoint keys differ")
    for k, v in result.items():
        items = [state[k] for state in states]
        if any(
            t.shape != v.shape or t.dtype != v.dtype or not t.isfinite().all()
            for t in items
        ):
            raise ValueError(f"Invalid source {k}")
        if k in parameters:
            result[k] = torch.stack(items).double().mean(0).to(v)
        elif not all(torch.equal(t, v) for t in items):
            raise ValueError(f"Buffer mismatch {k}")
    model.load_state_dict(result)
    if model.local.conv1.weight[:, 12:].count_nonzero():
        raise ValueError("Nonzero unused weights")
    return model


def sources(ctx, seeds=SEEDS):
    states, hashes = [], {}
    for s in seeds:
        parent = (base.OUTPUT if s < 3 else ROOT) / str(s) / "H60"
        cfg = job.read(parent / "config.json")
        state, row = rf.load_checkpoint(parent, cfg)
        if (
            cfg["seed"] != s
            or cfg["arm"] != "H60"
            or cfg["stage"] != "joint"
            or cfg["budget"] != 300000
            or cfg["parameters"] != 578274
            or cfg["od_input"] != "head"
            or cfg["sv"]
            or cfg["scale"] != 0.4
            or any(
                cfg[k] != ctx[-1][k]
                for k in ("sources", "protocol_sha256", "stats_sha256", "cache_sha256")
            )
        ):
            raise ValueError(f"Wrong parent {parent}")
        states.append(state)
        hashes[str(s)] = row["checkpoint_sha256"]
    return states, hashes


def shared(ctx, index):
    keys = SHARED[index]
    hashes, states, initial = {}, [], set()
    for key in keys:
        path = job.ROOT / "factors" / key
        row = job.read(path / "result.json")
        cfg = row["config"]
        if (
            cfg["task"] != key
            or cfg["stage"] != "joint"
            or not job.check(path, cfg)
            or cfg["config"]["protocol_sha256"] != ctx[-1]["protocol_sha256"]
        ):
            raise ValueError(key)
        checkpoint = torch.load(
            path / "final.pt", map_location="cpu", weights_only=True
        )
        if checkpoint["config"] != cfg:
            raise ValueError("Factor checkpoint mismatch")
        initial.add(cfg["initial"])
        hashes[key] = row["files"]["final.pt"]
        states.append(checkpoint["model"])
    if len(initial) != 1:
        raise ValueError("Expected identical initial weights")
    return states, hashes


def prepare(ctx, arm, s):
    model = base.NoSV("H60", s, ctx[-2])
    if arm == "aligned":
        states, hashes = shared(ctx, s)
    elif arm == "group":
        states, hashes = sources(ctx, range(5))
    elif arm in ARMS:
        states, hashes = sources(ctx, SEEDS if arm == "mean" else [s])
    else:
        raise ValueError(arm)
    averaged(model, states)
    plan = job.budget_plan(ctx, "fresh")
    cfg = dict(
        seed=s,
        arm=arm,
        source=hashes,
        initial=rf.old.state_digest(model),
        sha=train.plan_digest(plan),
        steps=len(plan),
        additional=sum(len(b[1]) for b in plan),
        protocol=ctx[-1]["protocol"],
        script=train.digest(__file__),
        trainer=train.digest(job.__file__),
        rates=train.digest(tail.__file__),
        recipe="joint-lower-restart",
        intermediate=[round(len(plan) * i / 4) for i in (1, 2, 3)],
    )
    return model, plan, cfg


@torch.inference_mode()
def export(ctx, model, folder, config):
    if not job.check(folder, config):
        raise ValueError("Missing endpoint")
    state = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    if state["config"] != config:
        raise ValueError("Different model")
    model.load_state_dict(state["model"])
    row = job.read(folder / "result.json")
    if rf.old.state_digest(model) != row["state"]:
        raise ValueError("Invalid weights")
    cache = ctx[0]
    ids = job.p4.chart_table().query("split=='test'").index.tolist()
    scores = rf.predict(model.eval(), cache, ids, job.DEVICE)
    frame = pd.DataFrame(
        [(i, scores[i], cache.frames[i]) for i in ids],
        columns=["beatmap_id", "score", "n_frames"],
    )
    path = folder / "test_scores.csv"
    train.save_file(path, lambda p: frame.to_csv(p, index=False))
    train.dump(
        folder / "test_meta.json",
        dict(
            checkpoint_sha256=row["files"]["final.pt"],
            test_scores_sha256=train.digest(path),
            charts=len(ids),
            arm=config["arm"],
            seed=config["seed"],
        ),
    )


def zero(ctx, model, arm, s, cfg):
    folder = ROOT / "zero" / (arm + str(s) if arm == "aligned" else arm)
    spec = dict(
        arm=arm, source=cfg["source"], initial=cfg["initial"], script=cfg["script"]
    )
    with job.lock(folder):
        if not job.check(folder, spec):
            job.finish(
                ctx,
                model,
                folder,
                spec,
                time.monotonic(),
                {},
                include_train=arm != "aligned",
            )
    return job.read(folder / "result.json")["val"]


def run(ctx, arm, s):
    model, plan, cfg = prepare(ctx, arm, s)
    model.to(job.DEVICE)
    if arm == "mean" and s == 0:
        for i in range(2):
            other, _, info = prepare(ctx, "aligned", i)
            print(
                "Shared zero",
                i,
                zero(ctx, other.to(job.DEVICE), "aligned", i, info),
                flush=True,
            )
            del other
    if arm in ("mean", "group") and s == 0 or arm == "aligned":
        print("Merged zero", arm, zero(ctx, model, arm, s, cfg), flush=True)
    folder = ROOT / "continue" / (arm + str(s))
    with job.lock(folder):
        optimizer = train.optimizer_for(model, "joint")
        if optimizer.state or rf.old.state_digest(model) != cfg["initial"]:
            raise ValueError("Invalid restart")
        with patch.object(train, "multiplier", partial(tail.rate, "joint", "lower")):
            job.fit(
                ctx,
                model,
                optimizer,
                folder,
                cfg,
                plan,
                intermediate=cfg["intermediate"],
            )
        export(ctx, model, folder, cfg)
        print("Exported", arm, s, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    arm, s = args.task[:-1], int(args.task[-1])
    if s not in SEEDS or arm not in (*ARMS, "aligned", "group"):
        raise ValueError(args.task)
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    context = nullcontext()
    if args.regenerated:
        from scripts.cnn_sv35_seed_host import RegeneratedCache

        context = patch.object(job.p4, "ChartCache", RegeneratedCache)
    with context:
        run(base.prepare(s), arm, s)


if __name__ == "__main__":
    main()
