"""End-to-end duration and dispersion readouts on the paired augmented H60 continuation."""
from __future__ import annotations

import argparse
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_augment_extension as ext

job, train, p4 = ext.job, ext.train, ext.p4
ROOT = ext.aug.eq.OUTPUT / "readout"
VARIANTS = ("T", "U", "TU")


def duration_stats(frames, training_ids):
    # Use the original (unshifted, unpadded) 100 Hz lengths. One vote per train chart.
    times = np.log(np.asarray([frames[k] for k in training_ids], dtype=np.float64) / 100)
    if not np.isfinite(times).all() or times.std() <= 0:
        raise ValueError("Invalid training log durations")
    return dict(mean=float(times.mean()), std=float(times.std()), charts=len(times))


def attach(net, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if "T" in variant:
        net.time_slope = nn.Parameter(torch.zeros(()))
    if "U" in variant:
        with torch.random.fork_rng(devices=[]):
            net.u_head = nn.Linear(96, 1)
        nn.init.zeros_(net.u_head.weight)
        nn.init.zeros_(net.u_head.bias)


def features(net, inputs, ids, device):
    """One chart forward. Pool the hidden state before projection by onset count."""
    x, od, p, lengths = inputs.batch(ids)
    p = p.to(device)
    pooled = []

    def capture(_module, args):
        # Avoid materializing a second full float32 hidden sequence.
        with torch.autocast(device.type, enabled=False):
            h = args[0]
            weight = p / p.sum(1, keepdim=True)
            pooled.append(torch.bmm(weight.unsqueeze(1), h.float()).squeeze(1))

    handle = net.local.head.register_forward_pre_hook(capture) if hasattr(net, "u_head") else None
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            d = net(x.to(device), od, p, lengths.to(device))
    finally:
        if handle is not None:
            handle.remove()
    d = d.float()
    shift = u = torch.zeros_like(d)
    if hasattr(net, "time_slope"):
        z = d.new_tensor([inputs.standard_time[i] for i in ids])
        shift = net.time_slope * z
    if hasattr(net, "u_head"):
        h, = pooled
        # A bounded log scale keeps the scale ratio finite and starts at u=0.
        u = .7 * net.u_head(F.layer_norm(h, (96,))).squeeze(1).tanh()
    return torch.stack((d + shift, u, shift), 1)


def logits(pred, ia, ib):
    d, u = pred[:, 0], pred[:, 1]
    variance = (2 * u).exp()
    return (d[ib] - d[ia]) * torch.rsqrt(.5 * (variance[ib] + variance[ia]))


def step(model, optimizer, cache, item, device, max_frames):
    """Replay both outputs when the matched 480k-frame grouping requires it."""
    ids, ia, ib, y, weights = item
    optimizer.zero_grad(set_to_none=True)
    batches = list(train.groups(ids, cache.frames, max_frames))
    order = {i: j for j, i in enumerate(i for group in batches for i in group)}
    reorder = torch.tensor([order[i] for i in ids], device=device)
    ia, ib, y, weights = [torch.as_tensor(v, device=device) for v in (ia, ib, y, weights)]
    replay = sum(len(g) * max(cache.frames[i] for i in g) for g in batches) > max_frames * 1.5
    with torch.set_grad_enabled(not replay):
        parts = [features(model, cache, g, device) for g in batches]
    if replay:
        for v in parts:
            v.requires_grad_(True)
    pred = torch.cat(parts)[reorder]
    loss = (F.binary_cross_entropy_with_logits(logits(pred, ia, ib), y, reduction="none") * weights).sum()
    loss.backward()
    if replay:
        for g, v in zip(batches, parts, strict=True):
            features(model, cache, g, device).backward(v.grad)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return loss.detach().item(), norm.item()


@torch.inference_mode()
def snapshot(ctx, net, folder, include_train=True):
    inputs, ds = ctx[:2]
    if inputs.cache.step is not None or net.local.conv1.weight[:, 12:].count_nonzero():
        raise ValueError("Unmasked inputs or training view during evaluation")
    net.eval()
    files, meta = {}, {}
    parts = ["val", "train"] if include_train else ["val"]
    for split in parts:
        ids = ds.ids if split == "val" else sorted(p4.chart_table().query("split == 'train'").index)
        values = {}
        for g in train.groups(ids, inputs.frames, job.rf.MAX_FRAMES):
            pred = features(net, inputs, g, job.DEVICE)
            values.update(zip(g, pred.tolist(), strict=True))
        if len(values) != len(ids) or not np.isfinite(list(values.values())).all():
            raise ValueError("Invalid chart readout")
        if split == "val":
            scores = {i: v[0] for i, v in values.items()}
            meta["val"] = ds.evaluate(scores)
            meta["unscaled"] = ds.evaluate(scores, beta=1.)
        table = pd.DataFrame([(i, *values[i], inputs.frames[i]) for i in ids],
                             columns=["beatmap_id", "score", "u", "time_shift", "n_frames"])
        dest = folder / f"{split}_scores.csv"
        train.save_file(dest, lambda f: table.to_csv(f, index=False))
        files[dest.name] = train.digest(dest)
    meta.update(od_slope=net.od_slope.item(), state=job.rf.old.state_digest(net),
                time_slope=net.time_slope.item() if hasattr(net, "time_slope") else 0.)
    net.train()
    return files, meta


def run(variant, seed, archive):
    folder = ROOT / variant / str(seed)
    with job.lock(folder):
        ctx = ext.aug.prepare("HA", seed, archive)
        net, cfg, plan = ext.prepare(ctx, 50)
        reference = ext.ROOT / "50" / str(seed)
        if cfg != job.read(reference / "config.json") or not job.check(reference, cfg):
            raise ValueError("Mismatched augmented 500k control")
        inputs = ctx[0]
        stats = duration_stats(inputs.frames, p4.chart_table().query("split == 'train'").index)
        inputs.standard_time = {i: (np.log(n/100)-stats["mean"])/stats["std"]
                                for i, n in inputs.frames.items()}
        attach(net, variant)
        cfg.update(variant=variant, objective="heteroscedastic_bt" if "U" in variant else "bt",
                   parameters=sum(p.numel() for p in net.parameters()), runner=cfg["script"],
                   script=train.digest(__file__), duration_scaler=stats, intermediate=[], milestones={})
        config = folder / "config.json"
        if config.exists() and job.read(config) != cfg:
            raise ValueError("Experiment identity changed")
        train.dump(config, cfg)
        if job.check(folder, cfg):
            return
        net.to(job.DEVICE)
        opt = train.optimizer_for(net, "joint")
        print("Starting", variant, seed, cfg["views"], cfg["plan"], flush=True)
        with (patch.object(job, "snapshot", snapshot), patch.object(train, "train_step", step),
              patch.object(train, "multiplier", partial(ext.tail.rate, "joint", "lower")),
              ext.aug.views(inputs.cache, plan, cfg)):
            job.fit(ctx, net, opt, folder, cfg, plan)
        if not job.check(folder, cfg) or {int(s["step"]) for s in opt.state.values()} != {len(plan)}:
            raise ValueError("Incomplete continuation")
        print("Verified", variant, seed, cfg["total_views"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("--archive", type=Path, default=Path("events.npz"))
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1., 9 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    run(args.variant, args.seed, args.archive)
