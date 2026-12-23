"""Full P4 training gradient and the actual noise distribution of H60 stochastic batches."""

import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_grad as sample  # noqa: E402
from scripts.master_table_fixed180 import pairs, weights  # noqa: E402

train, rf, p4, base = sample.train, sample.rf, sample.p4, sample.base
OUT = sample.OUT
DEVICE = torch.device("cuda")
FRAMES = 135000


def derivatives(x, table):
    a, b, y = table["ia"], table["ib"], table["y"]
    w = weights("record", table["pn"], table["n_players"])
    w = w / w.sum()
    z = x[b] - x[a]
    value = w @ (np.logaddexp(0, z) - y * z)
    v = w * (expit(z) - y)
    g = np.bincount(b, weights=v, minlength=len(x)) - np.bincount(
        a, weights=v, minlength=len(x)
    )
    if abs(g.sum()) > 1e-9 or not np.isfinite(g).all():
        raise ValueError("Invalid training gradient")
    return value, g


def vector(model):
    return torch.cat(
        [p.grad.flatten() for p in model.parameters() if p.requires_grad]
    ).detach()


def full_gradient(model, cache, ids, table):
    chunks = list(train.groups(ids, cache.frames, FRAMES))
    pos = {i: j for j, i in enumerate(ids)}
    x = np.empty(len(ids), float)
    model.train()
    with torch.no_grad():
        for g in chunks:
            x[[pos[i] for i in g]] = (
                train.forward(model, cache, g, DEVICE).cpu().numpy()
            )
    nll, coeff = derivatives(x, table)
    total = None
    maxerr = 0.0
    for g in chunks:
        idx = [pos[i] for i in g]
        model.zero_grad(set_to_none=True)
        z = train.forward(model, cache, g, DEVICE)
        maxerr = max(maxerr, float(np.abs(z.detach().cpu().numpy() - x[idx]).max()))
        z.backward(torch.as_tensor(coeff[idx], device=DEVICE, dtype=z.dtype))
        grad = vector(model).double()
        if total is None:
            total = grad
        else:
            total.add_(grad)
    if maxerr > 1e-5 or not torch.isfinite(total).all():
        raise ValueError(f"Gradient replay drift {maxerr}")
    return total, dict(
        nll=nll,
        score_norm=float(np.linalg.norm(coeff)),
        parameters=total.numel(),
        grad_norm=total.norm().item(),
        max_replay=maxerr,
        charts=len(ids),
        pairs=len(table["ia"]),
    )


def noise(model, cache, plan, total):
    opt = sample.Capture(model)
    stats = []
    norms = []
    g2 = total.square().sum().item()
    for item in plan:
        _, norm = train.train_step(model, opt, cache, item, DEVICE, FRAMES)
        g = vector(model).double() * max(1.0, norm + 1e-6)
        norms.append(norm)
        stats.append(
            [
                g.square().sum().item(),
                g.dot(total).item(),
                (g - total).square().sum().item(),
            ]
        )
    g_sq, dot, v = np.array(stats).T
    np.testing.assert_allclose(v, g_sq + g2 - 2 * dot, rtol=1e-8)
    return dict(
        l2=norms,
        dot=dot.tolist(),
        centered_sq=v.tolist(),
        noise=float(v.mean()),
        crit_micro=float(v.mean() / g2),
        crit_draws=float(4 * v.mean() / g2),
    )


def main():
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        3.8 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    rows = p4.load_records("train")
    ids = sorted(rows.beatmap_id.unique().tolist())
    table = pairs(rows, {i: j for j, i in enumerate(ids)})
    if len(table["ia"]) != 4920549 or len(ids) != 10761:
        raise ValueError("Training population mismatch")
    for s in (0, 1, 2):
        ctx = base.prepare(s)
        m, cfg = base.initialize(ctx, "H60", "joint")
        state, row = rf.load_checkpoint(base.OUTPUT / str(s) / "H60", cfg)
        m.load_state_dict(state)
        m.to(DEVICE).train()
        plan = sample.layout(rows, s, 4, 6)
        source = json.loads((OUT / f"{s}_4x6.json").read_text())["source"]
        if (
            source["checkpoint"] != row["checkpoint_sha256"]
            or source["plan"] != train.plan_digest(plan)
            or source["script"] != train.digest(sample.__file__)
        ):
            raise ValueError("Mismatch with stochastic reference")
        start = rf.old.state_digest(m)
        path = OUT / f"full_{s}.json"
        if path.exists():
            if json.loads(path.read_text())["script"] != train.digest(__file__):
                raise ValueError("Stale full result")
            continue
        print("Start", s, flush=True)
        g, stats = full_gradient(m, ctx[0], ids, table)
        print("Full", s, stats, flush=True)
        extra = noise(m, ctx[0], plan, g)
        if rf.old.state_digest(m) != start:
            raise ValueError("Frozen weights changed")
        train.dump(
            path, dict(source=source, script=train.digest(__file__), **stats, **extra)
        )
        print("Complete", s, extra["noise"], extra["crit_draws"], flush=True)
    print("All done", flush=True)


if __name__ == "__main__":
    main()
