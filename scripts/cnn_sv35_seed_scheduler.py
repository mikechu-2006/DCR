"""P4/SV35 H60 schedule comparison. Only monitor the designated validation families."""

import argparse
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_train as job  # noqa: E402
from scripts.master_table_fixed180 import fit_beta  # noqa: E402

ROOT = job.ROOT / "scheduler"
ARMS = ("cosine", "delayed", "plateau")
SEED = 20261217
OPTIONS = dict(
    mode="min",
    factor=0.5,
    patience=2,
    threshold=0.0003,
    threshold_mode="abs",
    cooldown=0,
)


def regions(ds):
    if ds.split != "val":
        raise ValueError("Require validation split")
    family = job.p4.chart_table().loc[ds.ids, "beatmapset_id"].to_numpy()
    keys, inverse = np.unique(family, return_inverse=True)
    select = (np.random.default_rng(SEED).permutation(len(keys)) % 3 == 0)[inverse]
    watch = select[ds.ia] & select[ds.ib]
    held = ~select[ds.ia] & ~select[ds.ib]
    if (select.sum(), watch.sum(), held.sum()) != (694, 12736, 54557):
        raise ValueError("Unexpected split counts")
    return select, watch, held


def checks(n):
    return [round(n * k / 20) for k in range(1, 21)]


def setup(ctx, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    model, old = job.base.initialize(ctx, "H60", "joint")
    plan = job.budget_plan(ctx, "replay")
    select, watch, held = regions(ctx[1])
    cfg = dict(
        arm=arm,
        seed=old["seed"],
        steps=len(plan),
        comparisons=sum(len(item[1]) for item in plan),
        sha=job.train.plan_digest(plan),
        warm=old["warm_sha256"],
        start=job.rf.old.state_digest(model),
        source=old["schedule_sha256"],
        script=job.train.digest(__file__),
        trainer=job.train.digest(job.__file__),
        options=OPTIONS,
        checks=checks(len(plan)),
        family_seed=SEED,
        monitor_ids=np.asarray(ctx[1].ids)[select].tolist(),
        monitor_pairs=int(watch.sum()),
        holdout_pairs=int(held.sum()),
    )
    return model, plan, cfg


class Policy:
    def __init__(self, opt, arm, n):
        self.opt, self.arm, self.n = opt, arm, n
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, min_lr=[0.1 * g["base_lr"] for g in opt.param_groups], **OPTIONS
        )

    def rate(self, step):
        """One-based index of the next update."""
        if not 1 <= step <= self.n:
            raise ValueError(step)
        if step <= round(0.05 * self.n) or self.arm == "cosine":
            return job.train.multiplier(step - 1, self.n)
        if self.arm == "delayed":
            delay = round(0.5 * self.n)
            progress = max(step - delay, 0) / (self.n - delay)
            return 0.55 + 0.45 * math.cos(math.pi * progress)
        if self.arm != "plateau":
            raise ValueError(self.arm)
        group = self.opt.param_groups[0]
        return group["lr"] / group["base_lr"]

    def apply(self, step):
        value = self.rate(step)
        for g in self.opt.param_groups:
            g["lr"] = value * g["base_lr"]
        return value

    def observe(self, step, nll):
        if step == self.n:
            return self.rate(step)
        if self.arm == "plateau":
            self.scheduler.step(nll)
        return self.rate(step + 1)


@torch.inference_mode()
def monitor(ctx, model, mask):
    ds = ctx[1]
    select, watch, _ = mask
    ids = np.asarray(ds.ids)[select].tolist()
    values = job.rf.predict(model.eval(), ctx[0], ids, job.DEVICE)
    model.train()
    x = np.full(len(ds.ids), np.nan)
    x[select] = [values[i] for i in ids]
    a, b, y, w = (t[watch] for t in (ds.ia, ds.ib, ds.y, ds.weight))
    beta = fit_beta(x, a, b, y, w)
    diff = x[b] - x[a]

    def loss(z):
        return float(np.average(np.logaddexp(0, z) - y * z, weights=w))

    return dict(beta=beta, nll=loss(beta * diff), raw=loss(diff))


def run(ctx, arm, folder):
    model, plan, cfg = setup(ctx, arm)
    if job.check(folder, cfg):
        return
    started = time.monotonic()
    model.to(job.DEVICE).train()
    opt = job.train.optimizer_for(model, "joint")
    policy = Policy(opt, arm, len(plan))
    regions_val = regions(ctx[1])
    records, area, offset = [], 0.0, 0
    dest = folder / "latest.pt"
    if dest.exists():
        saved = torch.load(dest, map_location="cpu", weights_only=True)
        if saved["config"] != cfg:
            raise ValueError("Inconsistent resume")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        policy.scheduler.load_state_dict(saved["scheduler"])
        records, area, offset = saved["records"], saved["area"], saved["step"]
    print(arm, cfg["seed"], offset, len(plan), flush=True)
    for i, item in enumerate(plan[offset:], offset + 1):
        rate = policy.apply(i)
        area += rate
        loss, norm = job.train.train_step(
            model, opt, ctx[0], item, job.DEVICE, job.rf.MAX_FRAMES
        )
        if not math.isfinite(loss + norm):
            raise FloatingPointError(i)
        if i not in cfg["checks"]:
            continue
        metrics = monitor(ctx, model, regions_val)
        if not all(math.isfinite(t) for t in metrics.values()):
            raise FloatingPointError(metrics)
        after = policy.observe(i, metrics["nll"])
        records.append(dict(step=i, rate=rate, next_rate=after, **metrics))
        print(records[-1], flush=True)
        if len(records) % 4 == 0:
            job.train.save_file(
                dest,
                lambda tmp: torch.save(
                    dict(
                        config=cfg,
                        step=i,
                        records=records,
                        area=area,
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        scheduler=policy.scheduler.state_dict(),
                    ),
                    tmp,
                ),
            )
    trace = folder / "trace.json"
    job.train.dump(trace, dict(records=records, mean_multiplier=area / len(plan)))
    job.finish(ctx, model, folder, cfg, started, {trace.name: job.train.digest(trace)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    dest = ROOT / str(args.seed) / args.arm
    with job.lock(dest):
        if args.regenerated:
            from scripts.cnn_sv35_seed_host import RegeneratedCache

            with patch.object(job.p4, "ChartCache", RegeneratedCache):
                ctx = job.base.prepare(args.seed)
        else:
            ctx = job.base.prepare(args.seed)
        run(ctx, args.arm, dest)


if __name__ == "__main__":
    main()
