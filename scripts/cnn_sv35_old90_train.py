"""H60 A995 shared 500k prefixes, paired 7042-step continuations and two L replicates."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_nocap_budget_train as prior, cnn_sv35_old90_plan as sample  # noqa: E402

exp, joint, job, train = prior.exp, prior.joint, prior.job, prior.train
ROOT, PLAN, p4 = sample.ROOT, sample.PLAN, sample.p4
MANIFEST = PLAN / "plans.json"


def context(seed):
    meta = job.read(MANIFEST)
    if (meta["manifest"] != train.digest(p4.SPLIT_INFO) or meta["script"] != train.digest(sample.__file__)
            or meta["train"] != p4.manifest()["coverage"]["train"]["rows_sha256"]):
        raise ValueError("Wrong A995 plan")
    with patch.object(exp.schedule, "PLAN", PLAN), patch.object(exp.schedule, "PROTOCOL", p4.PROTOCOL):
        ctx = exp.prepare(seed)
    ctx[-1].update(old90_source=train.digest(__file__), old90_manifest=train.digest(MANIFEST))
    return ctx


def continuation(ctx, arm):
    seed = ctx[-1]["seed"]
    meta = job.read(MANIFEST)["suffix"][str(seed)]
    base_arm = "Old90" if arm == "L" else arm
    ref = meta["arms"][base_arm]
    folder = (exp.ROOT if arm == "L" else ROOT) / "V" / str(seed)
    parent = job.read(folder / "result.json")
    cfg = parent["config"]
    expected = dict(ctx[-1])
    if arm == "L":
        for k in ("protocol", "manifest", "train_rows", "old90_source", "old90_manifest"):
            del expected[k]
        expected.update(protocol=exp.schedule.PROTOCOL, schedule=meta["v_schedule"])
        if parent["files"]["final.pt"] != meta["v_parent"]:
            raise ValueError("Changed V endpoint")
    expected.update(variant="V", target=50, stage="extension", joint_u_source=train.digest(joint.__file__),
                    objective="heteroscedastic_bounded", ridge=.01, arm="H60")
    if any(cfg.get(k) != v for k, v in expected.items()) or not job.check(folder, cfg):
        raise ValueError("Unverified 500k state")
    net = exp.base.NoSV("H60", seed, ctx[-2])
    exp.attach(net, "B")
    exp.attach(net, "U")
    ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(ck["model"])
    state = job.rf.old.state_digest(net)
    if ck["config"] != cfg or state != parent["state"]:
        raise ValueError("Checkpoint mismatch")
    path = PLAN / f"{base_arm}{seed}.npz"
    if train.digest(path) != ref["sha256"]:
        raise ValueError("Wrong archive")
    draws = exp.schedule.unpack(path)
    if (len(draws) != sample.STEPS or train.plan_digest(draws) != ref["digest"]
            or sum(np.count_nonzero(i[4]) for i in draws) != ref["retained"]
            or not {i for item in draws for i in item[0]}.issubset(ctx[1]["train"])
            or any(not np.isfinite(w).all() or w.min() < 0 or w.sum() <= 0 for *_, w in draws)):
        raise ValueError("Invalid A995 continuation")
    info = dict(cfg, budget_arm=arm, stage="budget", target=90, steps=len(draws),
                offset=cfg["offset"]+cfg["steps"], parent=parent["files"]["final.pt"],
                parent_state=state, initial=state, plan=ref["digest"], suffix_protocol=p4.PROTOCOL,
                total_views=cfg["total_views"]+ref["drawn"], retained=cfg["total_views"]+ref["retained"],
                recipe="joint-lower-restart", old90_manifest=train.digest(MANIFEST),
                old90_source=train.digest(__file__))
    return net, info, draws


def fit(ctx, folder, net, cfg, draws):
    with job.lock(folder):
        if job.check(folder, cfg):
            return
        train.dump(folder / "config.json", cfg)
        net.to(job.DEVICE)
        late = cfg["stage"] in ("extension", "budget")
        opt = exp.optimizer(net, "extension" if late else cfg["stage"])
        step = joint.step if late else partial(exp.link_step, variant="B")
        rate = partial(exp.ext.tail.rate, "joint", "lower") if late else train.multiplier
        finish = prior.finish if cfg["stage"] == "budget" else exp.finish
        with (patch.object(job, "finish", finish), patch.object(train, "train_step", step),
              patch.object(train, "multiplier", rate), exp.aug.views(ctx[0].cache, draws, cfg)):
            job.fit(ctx, net, opt, folder, cfg, draws)
        if not job.check(folder, cfg) or {int(g["step"]) for g in opt.state.values()} != {len(draws)}:
            raise ValueError("Invalid training endpoint")
        print("Verified", folder, cfg["total_views"], flush=True)


def run(seed, arm):
    ctx = context(seed)
    if arm == "base":
        with patch.object(exp, "ROOT", ROOT):
            for stage in ("warm", "joint"):
                fit(ctx, exp.folder_for("B", seed, stage), *exp.build(ctx, "B", stage))
            fit(ctx, exp.folder_for("V", seed, "extension"), *joint.build(ctx))
    elif arm == "L" and seed == 0:
        raise ValueError("Use frozen L/0")
    else:
        fit(ctx, ROOT / arm / str(seed), *continuation(ctx, arm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("arm", choices=("base", "L", "Old90", "F", "P"))
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(min(1., 9*2**30/torch.cuda.get_device_properties(0).total_memory))
    run(args.seed, args.arm)
