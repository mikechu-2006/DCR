"""V: add the bounded per-chart scale to the 300k B checkpoint and retain B's loss."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_nocap_train as exp  # noqa: E402

job, train, du = exp.job, exp.train, exp.du


def build(ctx):
    net, cfg, plan = exp.build(ctx, "B", "extension")
    if cfg["initial"] != cfg["parent_state"]:
        raise ValueError("V requires the exact B joint state, including the fitted link")
    exp.attach(net, "U")
    cfg.update(variant="V", objective="heteroscedastic_bounded", initial=job.rf.old.state_digest(net),
               parameters=sum(p.numel() for p in net.parameters()), joint_u_source=train.digest(__file__))
    return net, cfg, plan


def step(model, optimizer, cache, item, device, max_frames):
    ids, ia, ib, y, weights = item
    optimizer.zero_grad(set_to_none=True)
    batches = list(train.groups(ids, cache.frames, max_frames))
    order = {i: j for j, i in enumerate(i for g in batches for i in g)}
    reorder = torch.tensor([order[i] for i in ids], device=device)
    ia, ib, y, weights = [torch.as_tensor(v, device=device) for v in (ia, ib, y, weights)]
    replay = sum(len(g)*max(cache.frames[i] for i in g) for g in batches) > max_frames*1.5
    with torch.set_grad_enabled(not replay):
        parts = [du.features(model, cache, g, device) for g in batches]
    if replay:
        for v in parts:
            v.requires_grad_(True)
    pred = torch.cat(parts)[reorder]
    z, penalty = exp.link_logits(du.logits(pred, ia, ib), "B", model.link)
    loss = (weights*F.binary_cross_entropy_with_logits(z, y, reduction="none")).sum() + penalty
    loss.backward()
    if replay:
        for g, v in zip(batches, parts, strict=True):
            du.features(model, cache, g, device).backward(v.grad)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    exp.project("B", model.link)
    return loss.detach().item(), norm.item()


def run(seed):
    ctx = exp.prepare(seed)
    net, cfg, plan = build(ctx)
    folder = exp.folder_for("V", seed, "extension")
    with job.lock(folder):
        if job.check(folder, cfg):
            return
        train.dump(folder / "config.json", cfg)
        net.to(job.DEVICE)
        opt = exp.optimizer(net, "extension")
        rate = partial(exp.ext.tail.rate, "joint", "lower")
        with (patch.object(job, "finish", exp.finish), patch.object(train, "train_step", step),
              patch.object(train, "multiplier", rate), exp.aug.views(ctx[0].cache, plan, cfg)):
            job.fit(ctx, net, opt, folder, cfg, plan)
        if not job.check(folder, cfg) or {int(g["step"]) for g in opt.state.values()} != {len(plan)}:
            raise ValueError("Incomplete optimizer state")
        print("Verified V", seed, "extension", cfg["total_views"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(min(1., 9*2**30/torch.cuda.get_device_properties(0).total_memory))
    run(args.seed)
