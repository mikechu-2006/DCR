"""Measure finite changes in the full training NLL after one H60 AdamW step."""

import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_adam as adam  # noqa: E402

f, job = adam.f, adam.job


@torch.no_grad()
def score(model, cache, ids, table):
    x = np.empty(len(ids), float)
    pos = {v: i for i, v in enumerate(ids)}
    for g in f.train.groups(ids, cache.frames, f.FRAMES):
        x[[pos[i] for i in g]] = f.train.forward(model, cache, g, f.DEVICE).cpu().numpy()
    return float(f.derivatives(x, table)[0])


def experiment(seed, rows, ids, table):
    ctx = f.base.prepare(seed)
    ref = job.read(f.OUT / f"adam_{seed}.json")
    plan = f.sample.layout(rows, seed, 4, 6)
    model, _, start = job.load_start(ctx, f.DEVICE)
    if ref["source"] != start or ref["plan"] != f.train.plan_digest(plan):
        raise ValueError("Wrong AdamW state or plan")
    total, stats = f.full_gradient(model, ctx[0], ids, table)
    np.testing.assert_allclose(stats["nll"], ref["full"]["nll"], atol=1e-7)
    baseline = stats["nll"]
    results = {}
    for arm in ("sample", "full", "full_tenth", "full_no_m"):
        model, opt, source = job.load_start(ctx, f.DEVICE)
        if start != source:
            raise ValueError("Start changed")
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        before = [p.detach().clone() for p in params]
        if arm == "sample":
            f.train.train_step(model, opt, ctx[0], plan[0], f.DEVICE, f.FRAMES)
        else:
            for p, grad in zip(params, total.split([p.numel() for p in params])):
                p.grad = grad.reshape_as(p).to(p)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if arm == "full_no_m":
                for state in opt.state.values():
                    state["exp_avg"].zero_()
            if arm == "full_tenth":
                for group in opt.param_groups:
                    group["lr"] *= 0.1
            opt.step()
        delta = torch.cat(
            [(p.detach() - b).flatten() for p, b in zip(params, before)]
        ).double()
        slope = delta.dot(total).item()
        if arm in ("sample", "full"):
            expected = (
                ref["directional_change"][0] if arm == "sample" else ref["control"][1]
            )
            np.testing.assert_allclose(slope, expected, rtol=0.01, atol=1e-7)
        loss = score(model, ctx[0], ids, table)
        results[arm] = dict(
            projected=slope, nll=loss, change=loss - baseline, norm=delta.norm().item()
        )
        print(seed, arm, results[arm], flush=True)
    f.train.dump(
        f.OUT / f"step_{seed}.json",
        dict(source=start, script=f.train.digest(__file__), stats=stats, results=results),
    )


def main():
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        3.8 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    rows = f.p4.load_records("train")
    ids = sorted(rows.beatmap_id.unique().tolist())
    table = f.pairs(rows, {i: j for j, i in enumerate(ids)})
    for seed in range(3):
        experiment(seed, rows, ids, table)
    print("Done", flush=True)


if __name__ == "__main__":
    main()
