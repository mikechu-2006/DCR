"""Paired M: direct BT, oracle score regression, and oracle probabilities, then hard BT."""

import argparse
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_train as job, cnn_sv35_oracle_teacher as teacher  # noqa: E402

ROOT = teacher.ROOT
ARMS = ("bt", "mse", "soft")
MSE_SCALE = 0.125


def targets():
    info = job.read(ROOT / "teacher.json")
    if (
        info["train_rows"] != job.p4.manifest()["coverage"]["train"]["rows_sha256"]
        or info["sha256"] != job.train.digest(ROOT / "teacher.csv")
        or info["script"] != job.train.digest(teacher.__file__)
    ):
        raise ValueError("Incompatible train teacher")
    t = pd.read_csv(ROOT / "teacher.csv", float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True
    )
    rows = job.p4.load_records("train")
    ids = rows.loc[
        rows.groupby("player_id").beatmap_id.transform("size") > 1, "beatmap_id"
    ]
    np.testing.assert_array_equal(t.index, np.unique(ids))
    if not np.isfinite(t.score).all() or not t.core.isin([0, 1]).all():
        raise ValueError("Invalid teacher")
    return t.score.to_dict(), t.core.astype(bool).to_dict(), info["sha256"]


def relabel(item, arm, scores, core):
    ids, ia, ib, y, w = item
    if arm == "bt":
        return item
    x = np.array([scores[i] for i in ids])
    if arm == "soft":
        active = np.array([core[i] for i in ids])
        q = np.where(active[ia] & active[ib], expit(x[ib] - x[ia]), y)
        return ids, ia, ib, q.astype(np.float32), w
    if arm != "mse":
        raise ValueError(arm)
    # A record gets half the mass of each incident edge, even if it recurs in this update.
    mass = (
        np.bincount(ia, weights=w, minlength=len(ids))
        + np.bincount(ib, weights=w, minlength=len(ids))
    ) * 0.5
    return ids, ia, ib, x.astype(np.float32), mass.astype(np.float32)


def mse_step(model, opt, cache, item, device, max_frames):
    ids, _, _, target, mass = item
    opt.zero_grad(set_to_none=True)
    pos = {k: i for i, k in enumerate(ids)}
    total = 0.0
    # Per-chart MSE is separable across frame groups. No within-group renormalization.
    for group in job.train.groups(ids, cache.frames, max_frames):
        idx = [pos[i] for i in group]
        h = job.train.forward(model, cache, group, device)
        err = h - torch.as_tensor(target[idx], device=device)
        loss = (
            MSE_SCALE * (err.square() * torch.as_tensor(mass[idx], device=device)).sum()
        )
        loss.backward()
        total += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    return total.item(), norm.item()


def plans(ctx):
    seed = ctx[-1]["seed"]
    (warm, views), _ = job.base.schedules()[seed]
    h = ctx[3][:warm]
    j = []
    for item in ctx[3][warm:]:
        j.append(item)
        views += len(item[1])
        if views >= 150000:
            break
    if not 150000 <= views < 150060:
        raise ValueError(views)
    return h, j


def cfg_for(ctx, arm, stage, h, model, target_hash, source):
    common = ctx[-1]
    return dict(
        seed=common["seed"],
        arm=arm,
        model="M",
        stage=stage,
        objective=arm if stage == "warm" else "bt",
        steps=len(h),
        pairs=sum(len(item[1]) for item in h),
        plan=job.train.plan_digest(h),
        schedule=common["schedule_sha256"],
        protocol=common["protocol_sha256"],
        stats=common["stats_sha256"],
        sources=common["sources"],
        mse_scale=MSE_SCALE if arm == "mse" and stage == "warm" else None,
        trainer=job.train.digest(job.__file__),
        script=job.train.digest(__file__),
        start=job.rf.old.state_digest(model),
        teacher=target_hash if arm != "bt" else None,
        warm_sha256=source,
        parameters=sum(p.numel() for p in model.parameters()),
    )


def run(ctx, arm, folder):
    scores, core, key = targets()
    seed = ctx[-1]["seed"]
    model, old_cfg = job.base.initialize(ctx, "M", "warm")
    source = None
    for stage, h in zip(("warm", "joint"), plans(ctx), strict=True):
        path = folder / stage
        path.mkdir(parents=True, exist_ok=True)
        cfg = cfg_for(ctx, arm, stage, h, model, key, source)
        mode = cfg["objective"]
        if arm == "bt" and stage == "warm":
            # Reuse the exact original validation-independent 100k M weights.
            saved = job.base.OUTPUT / str(seed) / "M" / "warm" / "final.pt"
            old = torch.load(saved, map_location="cpu", weights_only=True)
            if old["config"] != old_cfg:
                raise ValueError("Unexpected original warm config")
            cfg["archive"] = job.train.digest(saved)
            if not job.check(path, cfg):
                model.load_state_dict(old["model"])
                job.finish(ctx, model.to(job.DEVICE), path, cfg, time.monotonic(), {})
        else:
            plan = [relabel(item, mode, scores, core) for item in h]
            model.to(job.DEVICE)
            opt = job.train.optimizer_for(model, stage)
            mid = (len(plan) // 2,)
            with patch.object(
                job.train,
                "train_step",
                mse_step if mode == "mse" else job.train.train_step,
            ):
                job.fit(ctx, model, opt, path, cfg, plan, intermediate=mid)
            del opt
        if not job.check(path, cfg):
            raise ValueError("Missing endpoint")
        cp = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
        model.cpu().load_state_dict(cp["model"])
        if (
            cp["config"] != cfg
            or job.rf.old.state_digest(model) != job.read(path / "result.json")["state"]
        ):
            raise ValueError("Bad checkpoint")
        source = job.train.digest(path / "final.pt")
    print("Finished", seed, arm, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    folder = ROOT / str(args.seed) / args.arm
    with job.lock(folder):
        if args.regenerated:
            from scripts.cnn_sv35_seed_host import RegeneratedCache

            with patch.object(job.p4, "ChartCache", RegeneratedCache):
                ctx = job.base.prepare(args.seed)
        else:
            ctx = job.base.prepare(args.seed)
        run(ctx, args.arm, folder)


if __name__ == "__main__":
    main()
