"""Paired A995 continuations of V. B uses shared pair thresholds, F mixes with fixed .4."""
from functools import partial
from pathlib import Path
from unittest.mock import patch
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_train as old, cnn_sv35_midtrain_plan as plan
from scripts import cnn_sv35_curve_export as scan
from dcr import cnn_performance_loss as roots

exp, job, train = old.exp, old.job, old.train
MIX = {"A": 0., "B": 1., "F": .5}


def thresholds(seed, cfg, draws):
    path = plan.PLAN / f"{seed}.npy"
    meta = job.read(path.with_suffix(".json"))
    delta = np.load(path, allow_pickle=False)
    if (meta["seed"] != seed or meta["plan"] != cfg["plan"] or meta["mapping"] != plan.MAPPING
            or meta["script"] != train.digest(plan.__file__) or meta["manifest"] != train.digest(old.MANIFEST)
            or meta["sha256"] != train.digest(path) or delta.dtype != np.float32
            or delta.shape != (meta["pairs"],) or not np.all((delta >= .01) & (delta <= 1.))
            or any(not (row[4] > 0).all() for row in draws)):
        raise ValueError("Invalid query budgets or filtered training pairs")
    ends = np.cumsum([len(row[1]) for row in draws])
    if len(ends) != meta["steps"] or ends[-1] != len(delta):
        raise ValueError("Misaligned queries")
    cfg.update(midpoint=meta, midtrain=train.digest(__file__), roots=train.digest(roots.__file__),
               export=train.digest(scan.__file__))
    return {id(row): d for row, d in zip(draws, np.split(delta, ends[:-1]), strict=True)}


def features(net, cache, group, device, ix, delta):
    x, od, p, lengths = cache.batch(group)
    p = p.to(device)
    pooled = []

    def capture(_module, args):
        with torch.autocast(device.type, enabled=False):
            w = p / p.sum(1, keepdim=True)
            pooled.append(torch.bmm(w.unsqueeze(1), args[0].float()).squeeze(1))

    with net.local.head.register_forward_pre_hook(capture):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            fixed, aux = net(x.to(device), od, p, lengths.to(device), return_details=True)
    h, = pooled
    u = .7 * net.u_head(F.layer_norm(h, (96,))).squeeze(1).tanh()
    # A chart may participate in five comparisons with different thresholds.
    d = roots.performance(aux["r"].index_select(0, ix), p.index_select(0, ix), delta, power=2)
    return torch.stack([d + aux["shift"][ix], u[ix], fixed[ix]], 1)


def objective(pred, link, y, w, mix):
    a, b = pred.chunk(2)
    inv = torch.rsqrt(.5*((2*b[:, 1]).exp() + (2*a[:, 1]).exp()))
    z, penalty = exp.link_logits((b[:, 0]-a[:, 0])*inv, "B", link)
    loss = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    if mix != 1:
        fixed, _ = exp.link_logits((b[:, 2]-a[:, 2])*inv, "B", link)
        loss = mix*loss + (1-mix)*F.binary_cross_entropy_with_logits(fixed, y, reduction="none")
    return (loss*w).sum() + penalty


def step(model, optimizer, cache, item, device, max_frames, *, budgets, mix):
    ids, ia, ib, y, w = item
    optimizer.zero_grad(set_to_none=True)
    batches = list(train.groups(ids, cache.frames, max_frames))
    replay = sum(len(g)*max(cache.frames[i] for i in g) for g in batches) > 1.5*max_frames
    # Match each endpoint to the chart's row inside its length bucket.
    ends = np.asarray(ids)[np.r_[ia, ib]]
    delta = np.tile(budgets[id(item)], 2)
    order, calls = [], []
    for g in batches:
        row = {i: j for j, i in enumerate(g)}
        pos = np.flatnonzero(np.isin(ends, g))
        ix = torch.tensor([row[i] for i in ends[pos]], device=device)
        calls.append((g, device, ix, torch.as_tensor(delta[pos], device=device)))
        order.extend(pos)
    reorder = torch.as_tensor(np.argsort(order), device=device)
    with torch.set_grad_enabled(not replay):
        parts = [features(model, cache, *args) for args in calls]
    if replay:
        for part in parts:
            part.requires_grad_(True)
    loss = objective(torch.cat(parts)[reorder], model.link, torch.as_tensor(y, device=device),
                     torch.as_tensor(w, device=device), mix)
    loss.backward()
    if replay:
        for args, part in zip(calls, parts, strict=True):
            features(model, cache, *args).backward(part.grad)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    exp.project("B", model.link)
    return loss.detach().item(), norm.item()


@torch.inference_mode()
def export(ctx, net, path, cfg):
    inputs, splits = ctx[:2]
    net.to(job.DEVICE).eval()
    cache = job.rf.old.Inputs(exp.Notes(), inputs.od)
    data = dict(grid=np.array(scan.GRID), seed=cfg["seed"], model=train.digest(path/"final.pt"))
    for part in ("val", "test"):
        ids = splits[part]
        rows = {}
        for group in train.groups(ids, cache.frames, job.rf.MAX_FRAMES):
            x, z, p, n = cache.batch(group)
            p = p.to(job.DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                d, aux = net(x.to(job.DEVICE), z, p, n.to(job.DEVICE), return_details=True)
            r = scan.curve(aux["r"], p, aux["shift"])
            torch.testing.assert_close(d, r[:, 2 + scan.ANCHOR], rtol=0, atol=0)
            rows.update(zip(group, r.cpu().numpy(), strict=True))
        data[part + "_ids"] = np.asarray(ids)
        data[part] = np.array([rows[i] for i in ids])
        ref = pd.read_csv(path / f"{part}_scores.csv", float_precision="round_trip")
        np.testing.assert_array_equal(ids, ref.beatmap_id)
        np.testing.assert_array_equal(data[part][:, 2 + scan.ANCHOR], ref.score)
    def save(tmp):
        with tmp.open("wb") as f:
            np.savez_compressed(f, **data)
    train.save_file(path/"curve.npz", save)
    train.dump(path/"verified.json", dict(curve=train.digest(path/"curve.npz"), model=data["model"]))
    print("Curve verified", path, flush=True)


def run(seed, arm):
    ctx = old.context(seed)
    # Seed 0 was moved from a 3090. Only its checkpoint is needed for warm start.
    # Verify it against the frozen manifest and model state, without copying scores.
    def parent_only(folder, expected):
        if folder != exp.ROOT / "V" / str(seed):
            raise ValueError("Unexpected parent")
        rec = job.read(folder/"result.json")
        return (rec["config"] == expected and train.digest(folder/"final.pt") ==
                job.read(old.MANIFEST)["suffix"][str(seed)]["v_parent"])
    with patch.object(job, "check", parent_only):
        net, cfg, draws = old.continuation(ctx, "L")
    folder = plan.ROOT / arm / str(seed)
    cfg.update(budget_arm=arm, dynamic_fraction=MIX[arm])
    budgets = thresholds(seed, cfg, draws)
    update = old.joint.step if arm == "A" else partial(step, budgets=budgets, mix=MIX[arm])
    with patch.object(old.joint, "step", update):
        old.fit(ctx, folder, net, cfg, draws)
    with job.lock(folder):
        net.load_state_dict(torch.load(folder/"final.pt", map_location="cpu", weights_only=True)["model"])
        export(ctx, net, folder, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("arm", choices=MIX)
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(min(1., 9*2**30/torch.cuda.get_device_properties(0).total_memory))
    run(args.seed, args.arm)
