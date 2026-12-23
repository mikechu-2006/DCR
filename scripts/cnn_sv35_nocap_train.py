"""Matched 100k S + 200k H60 + 200k H60 on uncapped P4. No evaluation labels here."""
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
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_nocap_plan as schedule, cnn_sv35_du_train as du  # noqa: E402

ext, train, job = du.ext, du.train, du.job
aug, base, p4 = ext.aug, ext.base, ext.p4
ROOT = schedule.ROOT
LINKS = {"A": "bt", "B": "bounded", "C": "noise", "R": "bounded_no_l2", "U": "heteroscedastic_bt"}
RIDGE = {"A": 0., "B": .01, "C": .001, "R": 0., "U": 0.}
STAGES = ("warm", "joint", "extension")


def attach(model, variant):
    if variant in ("B", "R", "C"):
        init = [1., .02] if variant == "C" else [0., 0.]
        model.link = torch.nn.Parameter(torch.tensor(init))
    elif variant == "U":
        du.attach(model, variant)
    elif variant != "A":
        raise ValueError(variant)


def link_logits(x, variant, link):
    """x is the raw d difference during training. Evaluation always exports raw d."""
    if variant in ("B", "R"):
        log_a, c = link.unbind()
        a = log_a.exp()
        z = a*x/(1 + (a/8 + c)*x.abs())
        return z, .5*RIDGE[variant]*link.square().sum()
    if variant != "C":
        raise ValueError(variant)
    k, eps = link.unbind()
    # Compute both tails directly even when sigmoid rounds to 1.
    def logp(t):
        return ((1-eps)*torch.sigmoid(t)+eps/2).clamp_min(torch.finfo(t.dtype).tiny).log()

    return logp(k*x) - logp(-k*x), .5*RIDGE[variant]*((k-1).square()+eps.square())


@torch.no_grad()
def project(variant, link):
    if variant == "C":
        link[0].clamp_(.5, 3.)
        link[1].clamp_(0., .3)
    else:
        link[0].clamp_(-np.log(2), np.log(2))
        link[1].clamp_(0., 1.)


def link_step(model, optimizer, cache, item, device, max_frames, *, variant):
    ids, ia, ib, y, weights = item
    optimizer.zero_grad(set_to_none=True)
    batches = list(train.groups(ids, cache.frames, max_frames))
    order = {i: j for j, i in enumerate(i for g in batches for i in g)}
    reorder = torch.tensor([order[i] for i in ids], device=device)
    ia, ib, y, weights = [torch.as_tensor(v, device=device) for v in (ia, ib, y, weights)]
    replay = sum(len(g)*max(cache.frames[i] for i in g) for g in batches) > max_frames*1.5
    with torch.set_grad_enabled(not replay):
        parts = [train.forward(model, cache, g, device) for g in batches]
    if replay:
        for v in parts:
            v.requires_grad_(True)
    d = torch.cat(parts)[reorder]
    z, penalty = link_logits(d[ib]-d[ia], variant, model.link)
    loss = (weights*F.binary_cross_entropy_with_logits(z, y, reduction="none")).sum() + penalty
    loss.backward()
    if replay:
        for g, v in zip(batches, parts, strict=True):
            train.forward(model, cache, g, device).backward(v.grad)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    project(variant, model.link)
    return loss.detach().item(), norm.item()


def optimizer(model, stage):
    opt = train.optimizer_for(model, "warm" if stage == "warm" else "joint")
    if hasattr(model, "link"):
        # Exclude only the two global link parameters from AdamW decay. Explicit L2 above.
        for group in opt.param_groups:
            group["params"] = [p for p in group["params"] if p is not model.link]
        opt.add_param_group(dict(params=[model.link], base_lr=3e-4, lr=3e-4, weight_decay=0.))
    return opt


def prepare(seed):
    meta = job.read(schedule.PLAN / "plans.json")
    ref = meta["plans"][str(seed)]
    f = schedule.PLAN / f"{seed}.npz"
    if meta["protocol"] != schedule.PROTOCOL or train.digest(f) != ref["sha256"]:
        raise ValueError("Invalid protocol or archive")
    plan = schedule.unpack(f)
    cut, joint, end = ref["steps"]
    if (train.plan_digest(plan) != ref["digest"] or train.plan_digest(plan[:joint]) != ref["prefix"]
            or len(plan) != end or end-joint != joint-cut):
        raise ValueError("Wrong paired draws")
    charts = p4.chart_table().sort_index()
    ids = {part: charts.index[charts.split == part].tolist() for part in ("train", "val", "test")}
    if not {k for item in plan for k in item[0]}.issubset(ids["train"]):
        raise ValueError("Non-training chart in plan")
    archive = Path("events.npz")
    if train.digest(archive) != aug.eq.EVENTS:
        raise ValueError("Unexpected training chart archive")
    cache = aug.RandomView(archive, seed)
    stats = job.read(base.moments.STATS)
    if (stats["protocol_sha256"] != train.digest(p4.SPLIT_INFO)
            or stats["cache_sha256"] != train.digest(p4.history.CACHE_DIR / "index.json")):
        raise ValueError("Wrong frozen chart inputs")
    scaler = stats["scaler"]
    z = charts.loc[ids["train"], "od"].to_numpy(float)
    np.testing.assert_allclose([z.mean(), z.std()], [scaler["mean"], scaler["std"]], rtol=0, atol=1e-12)
    od = ((charts.od-scaler["mean"])/scaler["std"]).astype(np.float32).to_dict()
    sources = {str(path.relative_to(p4.ROOT)): train.digest(path)
               for path in sorted([*list((p4.ROOT / "dcr").glob("cnn_*.py")),
                                   *list((p4.ROOT / "scripts").glob("cnn_*.py"))])
               if path.name in ("cnn_sv35_nocap_train.py", "cnn_sv35_nocap_plan.py", "cnn_sv35_du_train.py",
                                "cnn_history_train.py", "cnn_sv35_augment_train.py", "cnn_sv35_raster.py",
                                "cnn_rf.py", "cnn_rf_attention.py", "cnn_sv35_seed_tail.py", "cnn_history.py",
                                "cnn_sv35_train.py", "cnn_sv35_seed_train.py", "cnn_input_train.py")}
    cfg = dict(protocol=schedule.PROTOCOL, seed=seed, manifest=meta["manifest"], train_rows=meta["train"],
               schedule=ref["digest"], sources=sources, events=aug.eq.EVENTS, stats=train.digest(base.moments.STATS),
               precision="bf16", max_frames=job.rf.MAX_FRAMES, power=2, scale=.4, sv=False, od_input="head",
               random_mirror=True, mirror_prob=.5, jitter=True, phase_ms=20)
    return (job.rf.old.Inputs(cache, od), ids, ref, plan, stats, cfg)


def folder_for(variant, seed, stage):
    root = ROOT / variant / str(seed)
    return root if stage == "extension" else root / stage


def build(ctx, variant, stage):
    _, _, ref, full, stats, common = ctx
    seed = common["seed"]
    j = STAGES.index(stage)
    cut = [0, *ref["steps"]]
    lo, hi = cut[j:j+2]
    plan = full[lo:hi]
    arm = "S" if not j else "H60"
    model = base.NoSV(arm, seed, stats)
    cfg = dict(common, variant=variant, objective=LINKS[variant], ridge=RIDGE[variant], arm=arm, stage=stage,
               steps=len(plan), offset=lo, target=(10, 30, 50)[j], plan=train.plan_digest(plan),
               total_views=ref["views"][j], end_lr=.01 if j == 2 else .1)
    if variant != "U":
        attach(model, variant)
    if j:
        prev = "A" if variant == "U" else variant
        folder = folder_for(prev, seed, STAGES[j-1])
        row = job.read(folder / "result.json")
        pcfg = row["config"]
        if (any(pcfg[k] != v for k, v in common.items()) or pcfg["variant"] != prev
                or pcfg["stage"] != STAGES[j-1] or pcfg["offset"]+pcfg["steps"] != lo
                or not job.check(folder, pcfg)):
            raise ValueError("Mismatched stage parent")
        ck = torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
        if ck["config"] != pcfg:
            raise ValueError("Unexpected parent configuration")
        missing, extra = model.load_state_dict(ck["model"], strict=False)
        expected = {"attention."+k for k in model.attention.state_dict()} if j == 1 else set()
        if set(missing) != expected or extra:
            raise ValueError("Unmatched weights")
        cfg.update(parent=row["files"]["final.pt"], parent_state=row["state"])
    if variant == "U":
        if j != 2 or job.rf.old.state_digest(model) != cfg["parent_state"]:
            raise ValueError("U must fork from A at 300k")
        attach(model, variant)
    cfg.update(initial=job.rf.old.state_digest(model), parameters=sum(p.numel() for p in model.parameters()))
    return model, cfg, plan


class Notes:
    def __init__(self):
        self.source = p4.history.ChartCache(p4.history.CACHE_DIR)
        self.frames = self.source.frames

    def batch(self, ids):
        x, _, mass, lengths = self.source.batch(ids)
        x[:, 12:].zero_()
        return x, None, mass.float(), lengths


@torch.inference_mode()
def predictions(net, cache, ids):
    result = {}
    for g in train.groups(ids, cache.frames, job.rf.MAX_FRAMES):
        out = du.features(net, cache, g, job.DEVICE)
        result.update(zip(g, out[:, :2].tolist(), strict=True))
    vals = np.array([result[k] for k in ids])
    if not np.isfinite(vals).all() or np.max(np.abs(vals[:, 1])) > .700001:
        raise ValueError("Invalid predictions")
    return vals


@torch.inference_mode()
def finish(ctx, net, folder, cfg, started, files, **_):
    inputs, ids = ctx[:2]
    net.eval()
    if inputs.cache.step is not None or net.local.conv1.weight[:, 12:].count_nonzero():
        raise ValueError("Wrong evaluation view or nonzero inactive channels")
    checkpoint = folder / "final.pt"
    train.save_file(checkpoint, lambda p: torch.save(dict(model=net.state_dict(), config=cfg), p))
    files["final.pt"] = train.digest(checkpoint)
    valid = None
    for part in (("val", "test", "train") if cfg["target"] == 50 else ("val",)):
        if part == "test":
            inputs = job.rf.old.Inputs(Notes(), inputs.od)
            replay = predictions(net, inputs, ids["val"])
            np.testing.assert_array_equal(replay, valid)
        vals = predictions(net, inputs, ids[part])
        if part == "val":
            valid = vals
        frame = pd.DataFrame(dict(beatmap_id=ids[part], score=vals[:, 0], u=vals[:, 1],
                                  n_frames=[inputs.frames[k] for k in ids[part]]))
        dest = folder / f"{part}_scores.csv"
        train.save_file(dest, lambda p: frame.to_csv(p, index=False))
        files[dest.name] = train.digest(dest)
    params = net.link.tolist() if hasattr(net, "link") else []
    row = dict(config=cfg, runtime=job.runtime(), state=job.rf.old.state_digest(net), files=files,
               seconds=time.monotonic()-started, od_slope=net.od_slope.item(), link=params,
               val_exact=len(valid) if cfg["target"] == 50 else None)
    train.dump(folder / "result.json", row)
    print("Complete", cfg["stage"], row["seconds"], params, flush=True)


def run(variant, seed):
    ctx = prepare(seed)
    for stage in (("extension",) if variant == "U" else STAGES):
        net, cfg, plan = build(ctx, variant, stage)
        folder = folder_for(variant, seed, stage)
        with job.lock(folder):
            if job.check(folder, cfg):
                continue
            train.dump(folder / "config.json", cfg)
            net.to(job.DEVICE)
            opt = optimizer(net, stage)
            step = (partial(link_step, variant=variant) if hasattr(net, "link")
                    else du.step if variant == "U" else train.train_step)
            rate = partial(ext.tail.rate, "joint", "lower") if stage == "extension" else train.multiplier
            with (patch.object(job, "finish", finish), patch.object(train, "train_step", step),
                  patch.object(train, "multiplier", rate), aug.views(ctx[0].cache, plan, cfg)):
                job.fit(ctx, net, opt, folder, cfg, plan)
            if not job.check(folder, cfg) or {int(g["step"]) for g in opt.state.values()} != {len(plan)}:
                raise ValueError("Incomplete optimizer state")
            print("Verified", variant, seed, stage, cfg["total_views"], flush=True)
            del net, opt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=LINKS)
    parser.add_argument("seed", type=int, choices=range(3))
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(min(1., 9*2**30/torch.cuda.get_device_properties(0).total_memory))
    run(args.variant, args.seed)
