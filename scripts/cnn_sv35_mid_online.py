"""Replay the start of historical MidF, logging both predictions before each update.

Run from the original project root with the historical CUDA environment.
Writes aggregate statistics to stdout only. No checkpoint or per-pair exports.
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from scripts import cnn_sv35_midtrain_train as m


def prepare(seed):
    ctx = m.old.context(seed)

    def parent(folder, cfg):
        expected = m.job.read(m.old.MANIFEST)["suffix"][str(seed)]["v_parent"]
        return (
            folder == m.exp.ROOT / "V" / str(seed)
            and m.job.read(folder / "result.json")["config"] == cfg
            and m.train.digest(folder / "final.pt") == expected
        )

    with patch.object(m.job, "check", parent):
        model, cfg, draws = m.old.continuation(ctx, "L")
    cfg.update(budget_arm="F", dynamic_fraction=0.5)
    targets = m.thresholds(seed, cfg, draws)
    folder = m.plan.ROOT / "F" / str(seed)
    info = m.job.read(folder / "result.json")
    assert (
        cfg == info["config"]
        and m.train.digest(folder / "final.pt") == info["files"]["final.pt"]
    )
    return ctx[0], model, cfg, draws, targets, folder


@torch.no_grad()
def observe(pred, link, y, w):
    a, b = pred.chunk(2)
    inv = torch.rsqrt(0.5 * ((2 * b[:, 1]).exp() + (2 * a[:, 1]).exp()))
    hit, ce = [], []
    for k in (2, 0):
        z, _ = m.exp.link_logits((b[:, k] - a[:, k]) * inv, "B", link)
        hit.append((z.sign() + 1) / 2 == y)
        ce.append(m.F.binary_cross_entropy_with_logits(z, y, reduction="none"))
    f, d = hit
    gain, harm = d & ~f, f & ~d
    stats = torch.stack(
        (torch.ones_like(w), f, d, gain, harm, *ce, (ce[1] - ce[0]) * (d == f)), dim=1
    )
    return (w[:, None] * stats).double().cpu().numpy()


def run(seed, n=500):
    torch.cuda.set_per_process_memory_fraction(
        7 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    cache, net, cfg, draws, targets, folder = prepare(seed)
    assert 0 < n <= len(draws)
    net.to(m.job.DEVICE).train()
    opt = m.exp.optimizer(net, "extension")
    original = m.objective

    class StopForward(Exception):
        pass

    def probe(pred, link, y, w, mix):
        assert mix == 0.5
        parts.append(observe(pred.detach(), link.detach(), y, w))
        if phase == "endpoint":
            raise StopForward
        return original(pred, link, y, w, mix)

    for phase in ("online", "endpoint"):
        if phase == "endpoint":
            net.load_state_dict(
                torch.load(folder / "final.pt", map_location="cpu", weights_only=True)[
                    "model"
                ]
            )
            net.eval()
        parts, checks = [], {}
        with patch.object(m, "objective", probe):
            for i, item in enumerate(draws[:n]):
                for group in opt.param_groups:
                    group["lr"] = group["base_lr"] * m.exp.ext.tail.rate(
                        "joint", "lower", i, len(draws)
                    )
                cache.cache.set_step(cfg["offset"] + i)
                try:
                    with torch.set_grad_enabled(phase == "online"):
                        loss, norm = m.step(
                            net,
                            opt,
                            cache,
                            item,
                            m.job.DEVICE,
                            m.job.rf.MAX_FRAMES,
                            budgets=targets,
                            mix=0.5,
                        )
                    if i + 1 in (1, 10, 250) or (i + 1) % 100 == 0:
                        checks[i + 1] = [round(loss, 6), round(norm, 4)]
                        print(seed, i + 1, checks[i + 1], flush=True, file=sys.stderr)
                except StopForward:
                    assert phase == "endpoint"
                finally:
                    cache.cache.set_step(None)
        assert len(parts) == n
        values = np.concatenate(parts)
        query = np.sqrt(np.concatenate([targets[id(row)] for row in draws[:n]]))
        stats = {}
        for key, mask in (
            ("all", query > 0),
            ("low", query < 0.3),
            ("middle", (0.3 <= query) & (query < 0.5)),
            ("high", query >= 0.5),
        ):
            mass, fixed, mid, gain, harm, cf, cm, same = values[mask].sum(0)
            stats[key] = dict(
                n=int(mask.sum()),
                weight=mass / n,
                fixed=fixed / mass,
                mid=mid / mass,
                gain=gain / mass,
                harm=harm / mass,
                ce_fixed=cf / mass,
                ce_mid=cm / mass,
                ce_delta_no_flip=same / mass,
            )
        np.testing.assert_allclose(stats["all"]["weight"], 1.0, atol=1e-6)
        print(
            json.dumps(
                dict(seed=seed, phase=phase, steps=n, checks=checks, stats=stats)
            ),
            flush=True,
        )


if __name__ == "__main__":
    run(int(sys.argv[1]))
