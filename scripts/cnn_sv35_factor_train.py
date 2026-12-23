"""H60 paired d,u continuations for the 2 x 2 x 3 A995 experiment.

C30 builds the missing unfiltered Oracle parent using identical Pool30 settings.
All three suffixes start at exactly the same BT function and AdamW state.
Training workers see anonymous draws and validation chart inputs only.
"""

import argparse
from functools import partial
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_period_c as clean
from scripts import cnn_sv35_period_train as period

pool, exp, job, train = period.pool, period.exp, period.job, period.train
p4, joint = pool.old.p4, pool.old.joint
ROOT = p4.RUN_DIR / "factor50"
ARMS = ("A", "B", "C", "D")
LIMIT = {"bt": 0., "sat": 1., "floor": .25}


def parent_folder(arm, seed):
    root = {"A": pool.ROOT / "A", "B": period.ROOT / "C", "C": ROOT / "C30",
            "D": p4.RUN_DIR / "lambda30/L1"}[arm]
    return root / "A" / str(seed) / "joint"


def folder(arm, seed, objective):
    return ROOT / arm / objective / str(seed)


def checked_plan(arm, seed):
    directory = ROOT / "plans" / arm
    meta = job.read(directory / "plans.json")
    ref = meta["plans"][str(seed)]
    path = directory / f"{seed}.npz"
    filtered = arm in ("B", "D")
    base = p4.manifest()
    expected = dict(
        arm=arm, protocol=p4.PROTOCOL, manifest=train.digest(p4.SPLIT_INFO),
        train=clean.manifest()["train"] if filtered else base["coverage"]["train"]["rows_sha256"],
        period="C" if filtered else "A", policy="Base" if arm in ("A", "B") else "L1",
        period_manifest=train.digest(clean.INFO), oracle_cohort="a995_c",
        lambda_manifest=train.digest(p4.RUN_DIR / "lambda30/plans/L1/plans.json"),
        planner=train.digest(Path(__file__).with_name("cnn_sv35_factor_plan.py")),
    )
    if not expected.items() <= meta.items() or train.digest(path) != ref["sha256"]:
        raise ValueError(f"Unexpected plan for {arm}/{seed}")
    draws = exp.schedule.unpack(path)
    prefix = base["plans"][str(seed)]
    warm, end = prefix["warm"][0], prefix["end"][0]
    if arm == "C30":
        cuts = [warm, end]
        assert ref["baseline"] == prefix["sha256"]
    else:
        cuts = [end - warm]
        assert ref["parent"]["steps"] == [warm, end]
    assert ref["steps"] == cuts and len(draws) == cuts[-1]
    assert [sum(len(v[3]) for v in draws[:k]) for k in cuts] == ref["views"]
    assert train.plan_digest(draws) == ref["digest"]
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"ci", "pi", "ids", "a", "b", "y", "w"}
        assert np.isin(data["y"], [0., .5, 1.]).all() and (data["a"] != data["b"]).all()
        assert (data["w"] > 0).all()
        np.testing.assert_allclose(np.add.reduceat(data["w"].astype(float), data["pi"][:-1]), 1., atol=1e-6)
    return meta, ref, draws


def context(arm, seed):
    meta, ref, draws = checked_plan(arm, seed)
    with patch.object(exp.aug, "RandomView", partial(pool.PoolView, arm="A")):
        x, ids, _, _, stats, cfg = pool.old.context(seed)
    assert {i for row in draws for i in row[0]}.issubset(ids["train"])
    cfg.update(code="HA", variant_pool="A", ln_half=True, sigma_ms=0,
               pool_source=train.digest(pool.__file__), period_rule=meta["period"],
               train_rows=meta["train"], schedule=ref["digest"], sampling_arm=meta["policy"],
               factor_arm=arm, factor_source=train.digest(__file__),
               factor_manifest=train.digest(ROOT / "plans" / arm / "plans.json"),
               joint_u_source=train.digest(joint.__file__))
    return x, ids, ref, draws, stats, cfg


def attach(model):
    exp.attach(model, "U")
    # Same state layout and initialization, with the unused BT shape held at zero.
    model.link = torch.nn.Parameter(torch.zeros(2))


def build(ctx, objective):
    _, _, ref, draws, stats, common = ctx
    arm, seed, prefix = common["factor_arm"], common["seed"], ref["parent"]
    src = parent_folder(arm, seed)
    parent = job.read(src / "result.json")
    pcfg = parent["config"]
    expected = {k: common[k] for k in ("protocol", "seed", "manifest", "train_rows", "sources",
        "events", "stats", "precision", "max_frames", "power", "scale", "sv", "od_input",
        "random_mirror", "mirror_prob", "jitter", "phase_ms", "code", "variant_pool",
        "ln_half", "sigma_ms", "pool_source")}
    expected.update(arm="H60", stage="joint", variant="A", objective="bt", target=30,
                    offset=prefix["steps"][0], steps=prefix["steps"][1]-prefix["steps"][0],
                    schedule=prefix["digest"], total_views=prefix["views"][-1])
    if (not expected.items() <= pcfg.items() or pcfg.get("period_rule", "A") != common["period_rule"]
            or pcfg.get("sampling_arm", "Base") != common["sampling_arm"]
            or pcfg.get("noise_floor", 0.) or not job.check(src, pcfg)):
        raise ValueError(f"Wrong prefix {src}")
    ck = torch.load(src / "final.pt", map_location="cpu", weights_only=True)
    model = exp.base.NoSV("H60", seed, stats)
    model.load_state_dict(ck["model"])
    if ck["config"] != pcfg or job.rf.old.state_digest(model) != parent["state"]:
        raise ValueError(f"Wrong parent model {src}")
    attach(model)
    cfg = dict(common, arm="H60", stage="extension", variant="U", target=50, objective=objective,
               parent=parent["files"]["final.pt"], parent_state=parent["state"],
               parent_schedule=prefix["digest"], initial=job.rf.old.state_digest(model),
               parameters=sum(v.numel() for v in model.parameters()), plan=ref["digest"],
               steps=len(draws), offset=prefix["steps"][-1],
               total_views=pcfg["total_views"]+ref["views"][-1],
               end_lr=.01, recipe="joint-lower-restart", ridge=0.,
               link_init=[0., 0.], link_lr=3e-4, shape_limit=LIMIT[objective])
    return model, cfg, draws


def logits(x, link, objective):
    log_beta, shape = link.unbind()
    t = log_beta.exp() * x
    if objective == "bt":
        return t
    if objective == "sat":
        return t / (1. + shape * t.abs())
    if objective != "floor":
        raise ValueError(objective)
    # Log P(y|t) in both directions, so even confident reversals stay finite.
    # At e=0 the exact one-sided logit derivative is -2*sinh(t). Keep the
    # starting BT value and d gradient exact. Bound only this boundary
    # derivative beyond |t|=40 so its squared float32 norm cannot overflow.
    log_e = shape.clamp_min(torch.finfo(t.dtype).tiny).log()
    log_scale = torch.log1p(-2 * shape)
    pos = torch.logaddexp(log_e, log_scale + F.logsigmoid(t))
    neg = torch.logaddexp(log_e, log_scale + F.logsigmoid(-t))
    boundary = t - shape * (2 * t.clamp(-40, 40).sinh())
    return torch.where(shape == 0, boundary, pos - neg)


@torch.no_grad()
def project(link, objective):
    link[0].clamp_(math.log(.05), math.log(5.))
    link[1].clamp_(0., LIMIT[objective])


def instrumented_step(cfg):
    # joint.step routes heteroscedastic x through these functions and keeps
    # the original long-chart replay, weight normalization and global clip.
    objective = cfg["objective"]
    window = []

    def forward(x, _variant, link):
        return logits(x, link, objective), 0.

    def bound(_variant, link):
        project(link, objective)

    def step(model, optimizer, inputs, item, device, max_frames):
        with patch.object(exp, "link_logits", forward), patch.object(exp, "project", bound):
            loss, norm = joint.step(model, optimizer, inputs, item, device, max_frames)
        window.append(norm)
        position = inputs.cache.step + 1 - cfg["offset"]
        if position in (1, 10, cfg["steps"]) or position % 250 == 0:
            log_beta, shape = model.link.tolist()
            print("Link", position, objective, "beta", math.exp(log_beta), "shape", shape,
                  "clip", sum(n > 1 for n in window), "/", len(window), "max_norm", max(window),
                  flush=True)
            window.clear()
        return loss, norm

    return step


def save_scores(inputs, net, ids, dest):
    vals = exp.predictions(net, inputs, ids)
    frame = pd.DataFrame(dict(beatmap_id=ids, score=vals[:, 0], u=vals[:, 1],
                              n_frames=[inputs.frames[i] for i in ids]))
    train.save_file(dest, lambda tmp: frame.to_csv(tmp, index=False))
    return train.digest(dest)


@torch.inference_mode()
def finish(ctx, net, folder, cfg, started, files, **_):
    inputs, ids = ctx[:2]
    net.eval()
    if inputs.cache.step is not None or net.local.conv1.weight[:, 12:].count_nonzero():
        raise ValueError("Unexpected evaluation view")
    checkpoint = folder / "final.pt"
    train.save_file(checkpoint, lambda tmp: torch.save(dict(model=net.state_dict(), config=cfg), tmp))
    files["final.pt"] = train.digest(checkpoint)
    files["val_scores.csv"] = save_scores(inputs, net, ids["val"], folder / "val_scores.csv")
    row = dict(config=cfg, runtime=job.runtime(), state=job.rf.old.state_digest(net), files=files,
               seconds=time.monotonic()-started, od_slope=net.od_slope.item(), link=net.link.tolist())
    train.dump(folder / "result.json", row)
    print("Complete", folder, row["seconds"], row["link"], flush=True)


@torch.inference_mode()
def export_test(ctx, model, cfg, dest):
    from scripts import cnn_sv35_combo92_export as held
    if not job.check(dest, cfg):
        raise ValueError(f"Missing extension {dest}")
    result = job.read(dest / "result.json")
    ck = torch.load(dest / "final.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    if ck["config"] != cfg or job.rf.old.state_digest(model) != result["state"]:
        raise ValueError("Extension model mismatch")
    model.to(job.DEVICE).eval()
    inputs = job.rf.old.Inputs(held.Heldout(p4.chart_table().sort_index()), ctx[0].od)
    ids = ctx[1]
    previous = pd.read_csv(dest / "val_scores.csv", float_precision="round_trip")
    np.testing.assert_array_equal(previous.beatmap_id, ids["val"])
    np.testing.assert_array_equal(previous.n_frames, [inputs.frames[i] for i in ids["val"]])
    np.testing.assert_array_equal(previous[["score", "u"]].to_numpy(),
                                  exp.predictions(model, inputs, ids["val"]))
    digest = save_scores(inputs, model, ids["test"], dest / "test_scores.csv")
    train.dump(dest / "export.json", dict(checkpoint=result["files"]["final.pt"], mass=held.MASS_SHA,
               val=result["files"]["val_scores.csv"], test=digest, runtime=job.runtime()))


def run(arm, seed, objective=None, export=False):
    if arm == "C30":
        if objective or export:
            raise ValueError("C30 takes no branch or export option")
        with patch.object(period, "ROOT", ROOT), patch.object(period, "context", context):
            period.run(arm, seed)
        return
    if arm not in ARMS or objective not in LIMIT:
        raise ValueError((arm, objective))
    ctx = context(arm, seed)
    net, cfg, draws = build(ctx, objective)
    dest = folder(arm, seed, objective)
    with job.lock(dest):
        if export:
            return export_test(ctx, net, cfg, dest)
        if job.check(dest, cfg):
            return
        train.dump(dest / "config.json", cfg)
        net.to(job.DEVICE)
        opt = exp.optimizer(net, "extension")
        rate = partial(exp.ext.tail.rate, "joint", "lower")
        with (patch.object(job, "finish", finish), patch.object(train, "train_step", instrumented_step(cfg)),
              patch.object(train, "multiplier", rate), exp.aug.views(ctx[0].cache, draws, cfg)):
            job.fit(ctx, net, opt, dest, cfg, draws, include_train=False)
        if (not job.check(dest, cfg) or ctx[0].cache.step is not None
                or {int(g["step"]) for g in opt.state.values()} != {len(draws)}):
            raise ValueError(f"Incomplete continuation {dest}")
        print("Verified", dest, cfg["total_views"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("C30", *ARMS))
    parser.add_argument("seed", choices=range(3), type=int)
    parser.add_argument("objective", nargs="?", choices=LIMIT)
    parser.add_argument("--export-test", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0] in {
        "3", "GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5"
    }:
        raise SystemExit("GPU 3 is reserved")
    torch.cuda.set_per_process_memory_fraction(
        min(1., 10 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    run(args.arm, args.seed, args.objective, args.export_test)
