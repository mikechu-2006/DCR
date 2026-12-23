"""H60 convergence controls. Continue the original AdamW state, without any test access."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_train as base  # noqa: E402

rf, train, p4 = base.rf, base.train, base.p4
ROOT = p4.RUN_DIR / "seeds"
DEVICE = torch.device("cuda")


def read(path):
    return json.loads(path.read_text())


def runtime():
    return dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        job=os.environ.get("SLURM_JOB_ID"),
    )


@contextmanager
def lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "job.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check(folder, cfg):
    if not (folder / "result.json").exists():
        return False
    row = read(folder / "result.json")
    if row["config"] != cfg or any(
        train.digest(folder / f) != h for f, h in row["files"].items()
    ):
        raise ValueError(f"Mismatched endpoint {folder}")
    return True


def budget_plan(ctx, arm):
    seed = ctx[-1]["seed"]
    (warm, _), (end, _) = base.schedules()[seed]
    if train.plan_digest(ctx[3][:end]) != p4.manifest()["plans"][str(seed)]["sha256"]:
        raise ValueError("Schedule mismatch")
    if arm == "replay":
        return ctx[3][warm:end]
    if arm == "fresh":
        extended = p4.training_plan(seed, 600000)
        if (
            len(extended) < end + (end - warm)
            or train.plan_digest(extended[:end]) != ctx[-1]["schedule_sha256"]
        ):
            raise ValueError("Wrong fresh schedule prefix")
        return extended[end : end + (end - warm)]
    if arm == "baseline":
        return []
    raise ValueError(arm)


def load_start(ctx, device):
    model, cfg = base.initialize(ctx, "H60", "joint")
    folder = base.OUTPUT / str(cfg["seed"]) / "H60"
    state, row = rf.load_checkpoint(folder, cfg)
    pt = folder / "latest.pt"
    latest = torch.load(pt, map_location="cpu", weights_only=True)
    if (
        latest["config"] != cfg
        or latest["step"] != cfg["steps"]
        or latest["probes"] != row["probes"]
        or state.keys() != latest["model"].keys()
        or not all(torch.equal(v, latest["model"][k]) for k, v in state.items())
    ):
        raise ValueError("Optimizer not from requested final state")
    model.load_state_dict(state)
    model.to(device)
    optimizer = train.optimizer_for(model, "joint")
    optimizer.load_state_dict(latest["optimizer"])
    steps = cfg["steps"] - base.schedules()[cfg["seed"]][0][0]
    if any(
        not math.isclose(g["lr"], 0.1 * g["base_lr"]) for g in optimizer.param_groups
    ) or {int(a["step"].item()) for a in optimizer.state.values()} != {steps}:
        raise ValueError("Wrong endpoint learning rate or optimizer step")
    return (
        model,
        optimizer,
        dict(
            checkpoint=row["checkpoint_sha256"],
            latest=train.digest(pt),
            lr=[g["lr"] for g in optimizer.param_groups],
            origin_steps=steps,
            seed=cfg["seed"],
            start=rf.old.state_digest(model),
            views=cfg["views"],
            source=cfg["schedule_sha256"],
        ),
    )


@torch.inference_mode()
def snapshot(ctx, model, folder, include_train=True):
    folder.mkdir(exist_ok=True, parents=True)
    cache, ds = ctx[:2]
    model.eval()
    files = {}
    meta = {}
    if model.local.conv1.weight[:, 12:].count_nonzero():
        raise ValueError("Inactive channels changed")
    for part in ("val", "train") if include_train else ("val",):
        ids = (
            ds.ids
            if part == "val"
            else sorted(p4.chart_table().query("split=='train'").index.tolist())
        )
        scores = rf.predict(model, cache, ids, DEVICE)
        if scores.keys() != set(ids) or not np.isfinite(list(scores.values())).all():
            raise ValueError("Invalid predictions")
        if part == "val":
            meta["val"] = ds.evaluate(scores)
            meta["unscaled"] = ds.evaluate(scores, beta=1.0)
        data = pd.DataFrame(
            dict(
                beatmap_id=ids,
                score=[scores[i] for i in ids],
                n_frames=[cache.frames[i] for i in ids],
            )
        )
        dest = folder / f"{part}_scores.csv"
        train.save_file(dest, lambda p: data.to_csv(p, index=False))
        files[dest.name] = train.digest(dest)
    meta.update(od_slope=model.od_slope.item(), state=rf.old.state_digest(model))
    model.train()
    return files, meta


def finish(
    ctx, model, folder, cfg, started, files, save_model=True, include_train=True
):
    extra, report = snapshot(ctx, model, folder, include_train)
    files.update(extra)
    if save_model:
        dest = folder / "final.pt"
        train.save_file(
            dest, lambda p: torch.save(dict(model=model.state_dict(), config=cfg), p)
        )
        files[dest.name] = train.digest(dest)
    train.dump(
        folder / "result.json",
        dict(
            config=cfg,
            runtime=runtime(),
            files=files,
            seconds=time.monotonic() - started,
            **report,
        ),
    )
    print("Complete", folder, report["val"], flush=True)


def fit(
    ctx,
    model,
    optimizer,
    folder,
    cfg,
    plan,
    *,
    constant=False,
    intermediate=(),
    include_train=True,
):
    if check(folder, cfg):
        return
    start = time.monotonic()
    latest = folder / "latest.pt"
    offset = 0
    files = {}
    if latest.exists():
        data = torch.load(latest, map_location="cpu", weights_only=True)
        if data["config"] != cfg:
            raise ValueError("Incompatible restart")
        model.load_state_dict(data["model"])
        optimizer.load_state_dict(data["optimizer"])
        offset = data["step"]
        files = data["files"]
    print(runtime(), folder, len(plan), offset, cfg.get("seed"), flush=True)
    n = len(plan)
    model.train()
    tick = time.monotonic()
    for step, item in enumerate(plan[offset:], offset + 1):
        if not constant:
            for g in optimizer.param_groups:
                g["lr"] = g["base_lr"] * train.multiplier(step - 1, n)
        loss, norm = train.train_step(
            model, optimizer, ctx[0], item, DEVICE, rf.MAX_FRAMES
        )
        if not math.isfinite(loss + norm):
            raise FloatingPointError(step)
        if step % 250 == 0 or step in intermediate or step == n:
            print(
                "Step",
                step,
                n,
                round(loss, 6),
                round(norm, 4),
                round(time.monotonic() - tick, 1),
                flush=True,
            )
            tick = time.monotonic()
        if step in intermediate:
            sub = f"step{step}"
            hashes, row = snapshot(ctx, model, folder / sub, False)
            train.dump(folder / sub / "metrics.json", row)
            files.update({sub + "/" + f: h for f, h in hashes.items()})
            files[sub + "/metrics.json"] = train.digest(folder / sub / "metrics.json")
        if step % 500 == 0 or step in intermediate or step == n:
            train.save_file(
                latest,
                lambda p: torch.save(
                    dict(
                        config=cfg,
                        step=step,
                        files=files,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                    ),
                    p,
                ),
            )
    finish(ctx, model, folder, cfg, start, files, include_train=include_train)


def run(ctx, arm):
    seed = ctx[-1]["seed"]
    folder = ROOT / str(seed) / arm
    with lock(folder):
        model, opt, origin = load_start(ctx, DEVICE)
        plan = budget_plan(ctx, arm)
        intermediates = [round(len(plan) * i / 4) for i in (1, 2, 3)] if plan else []
        cfg = dict(
            origin,
            arm=arm,
            steps=len(plan),
            additional=sum(len(item[1]) for item in plan),
            sha=train.plan_digest(plan),
            script=train.digest(__file__),
            intermediate=intermediates,
        )
        if arm == "baseline":
            if not check(folder, cfg):
                finish(ctx, model, folder, cfg, time.monotonic(), {}, save_model=False)
        else:
            fit(
                ctx,
                model,
                opt,
                folder,
                cfg,
                plan,
                constant=True,
                intermediate=intermediates,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("arm", choices=("baseline", "fresh", "replay", "all"))
    args = parser.parse_args()
    os.umask(0o077)
    ctx = base.prepare(args.seed)
    for arm in ("baseline", "fresh", "replay") if args.arm == "all" else [args.arm]:
        run(ctx, arm)


if __name__ == "__main__":
    main()
