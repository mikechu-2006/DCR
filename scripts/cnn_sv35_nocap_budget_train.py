"""One matched extension of V/0. Training never needs player IDs, val or test labels."""
from __future__ import annotations

import argparse
from functools import partial
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_nocap_budget_plan as sample, cnn_sv35_nocap_joint_u as joint  # noqa: E402

exp, job, train = joint.exp, joint.job, joint.train


def build(ctx, arm):
    path = sample.PLAN / "budget.json"
    meta = job.read(path)
    ref = meta["plans"][arm]
    src = exp.ROOT / "V" / str(sample.SEED)
    row = job.read(src / "result.json")
    pcfg = row["config"]
    if (meta["protocol"] != exp.schedule.PROTOCOL or meta["seed"] != sample.SEED
            or meta["plan_script"] != train.digest(sample.__file__)
            or any(pcfg.get(k) != v for k, v in ctx[-1].items())
            or pcfg["variant"] != "V" or pcfg["joint_u_source"] != train.digest(joint.__file__)
            or pcfg["objective"] != "heteroscedastic_bounded" or pcfg["ridge"] != .01
            or pcfg["total_views"] != meta["prefix"]["drawn"] or pcfg["schedule"] != meta["prefix_digest"]
            or pcfg["offset"]+pcfg["steps"] != meta["start"]
            or row["files"]["final.pt"] != meta["parent"] or not job.check(src, pcfg)):
        raise ValueError("V/0 or source files changed")
    ck = torch.load(src / "final.pt", map_location="cpu", weights_only=True)
    net = exp.base.NoSV("H60", sample.SEED, ctx[-2])
    exp.attach(net, "B")
    exp.attach(net, "U")
    net.load_state_dict(ck["model"])
    state = job.rf.old.state_digest(net)
    if ck["config"] != pcfg or state != meta["parent_state"] or state != row["state"]:
        raise ValueError("Wrong initial state")
    draws = sample.PLAN / (arm+".npz")
    if train.digest(draws) != ref["sha256"]:
        raise ValueError("Invalid draws")
    plan = exp.schedule.unpack(draws)
    if (len(plan) != ref["steps"] or train.plan_digest(plan) != ref["digest"]
            or sum(len(z[1]) for z in plan) != ref["drawn"]
            or sum(np.count_nonzero(z[4]) for z in plan) != ref["retained"]
            or not {i for z in plan for i in z[0]}.issubset(ctx[1]["train"])
            or any(not np.isfinite(w).all() or w.min() < 0 or w.sum() <= 0 for *_, w in plan)):
        raise ValueError("Draw audit failed")
    cfg = dict(pcfg, budget_arm=arm, stage="budget", target=90, steps=ref["steps"],
               total_views=pcfg["total_views"]+ref["drawn"], retained=pcfg["total_views"]+ref["retained"],
               offset=meta["start"], plan=ref["digest"], parent=meta["parent"], initial=state,
               parent_state=state, budget_manifest=train.digest(path), budget_source=train.digest(__file__),
               budget_plan_source=meta["plan_script"], recipe="joint-lower-restart")
    return net, cfg, plan


@torch.inference_mode()
def finish(ctx, net, folder, cfg, started, files, **_):
    """Export all three splits at the new endpoint and verify exact validation replay."""
    inputs, ids = ctx[:2]
    net.eval()
    if inputs.cache.step is not None or net.local.conv1.weight[:, 12:].count_nonzero():
        raise ValueError("Unexpected evaluation input")
    checkpoint = folder / "final.pt"
    train.save_file(checkpoint, lambda p: torch.save(dict(model=net.state_dict(), config=cfg), p))
    files["final.pt"] = train.digest(checkpoint)
    ref = exp.predictions(net, inputs, ids["val"])
    cache = job.rf.old.Inputs(exp.Notes(), inputs.od)
    for part in ("val", "test", "train"):
        vals = exp.predictions(net, cache, ids[part])
        if part == "val":
            np.testing.assert_array_equal(vals, ref)
        frame = pd.DataFrame(dict(beatmap_id=ids[part], score=vals[:, 0], u=vals[:, 1],
                                  n_frames=[cache.frames[k] for k in ids[part]]))
        dest = folder / f"{part}_scores.csv"
        train.save_file(dest, lambda p: frame.to_csv(p, index=False))
        files[dest.name] = train.digest(dest)
    row = dict(config=cfg, runtime=job.runtime(), state=job.rf.old.state_digest(net), files=files,
               seconds=time.monotonic()-started, od_slope=net.od_slope.item(), link=net.link.tolist(),
               val_exact=len(ref))
    train.dump(folder / "result.json", row)
    print("Complete", cfg["budget_arm"], row["seconds"], row["link"], flush=True)


def run(arm):
    folder = sample.ROOT / arm / str(sample.SEED)
    with job.lock(folder):
        ctx = exp.prepare(sample.SEED)
        net, cfg, plan = build(ctx, arm)
        if job.check(folder, cfg):
            return
        train.dump(folder / "config.json", cfg)
        net.to(job.DEVICE)
        opt = exp.optimizer(net, "extension")
        rate = partial(exp.ext.tail.rate, "joint", "lower")
        with (patch.object(job, "finish", finish), patch.object(train, "train_step", joint.step),
              patch.object(train, "multiplier", rate), exp.aug.views(ctx[0].cache, plan, cfg)):
            job.fit(ctx, net, opt, folder, cfg, plan)
        if not job.check(folder, cfg) or {int(g["step"]) for g in opt.state.values()} != {len(plan)}:
            raise ValueError("Incomplete optimizer state")
        print("Verified", arm, cfg["total_views"], cfg["retained"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=sample.ARMS)
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(min(1., 9*2**30/torch.cuda.get_device_properties(0).total_memory))
    run(args.arm)
