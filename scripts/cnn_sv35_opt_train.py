"""SV35 H60 fixed training compute. Pair final, EMA and SWA within each trajectory."""

import argparse
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_tail as tail  # noqa: E402

job = tail.job
ROOT = job.ROOT / "opt"
DECAYS = {"base": 0.01, "zero": 0.0, "strong": 0.3, "flat": 0.01, "wide": 0.01}
OUTPUTS = ("last", "ema", "swa")


def schedule(arm, step, n):
    # step is one-based and includes the original shared prefix, if present.
    if arm == "flat" and step > tail.cut(n):
        return 0.1
    return tail.rate("joint", "lower", step - 1, n)


def set_decay(opt, decay):
    for group in opt.param_groups:
        if group["weight_decay"] != 0.0:
            if group["weight_decay"] != 0.01:
                raise ValueError("Unexpected initial AdamW decay")
            group["weight_decay"] = decay


def averaging(n):
    start = tail.cut(n)
    return dict(
        start=start,
        half_life=max(1, round(0.04 * n)),
        swa_steps=[start + round((n - start) * i / 16) for i in range(1, 17)],
    )


class Averages:
    """Buffer-free weight averages. Immutable input statistics stay in the model."""

    def __init__(self, model, settings):
        self.settings = settings
        self.params = dict(model.named_parameters())
        self.values = {}
        self.count = 0

    @torch.no_grad()
    def update(self, step):
        if step <= self.settings["start"]:
            return
        weights = {"ema": 1.0 - 0.5 ** (1 / self.settings["half_life"])}
        if step in self.settings["swa_steps"]:
            self.count += 1
            weights["swa"] = 1.0 / self.count
        for label, weight in weights.items():
            if label not in self.values:
                self.values[label] = {
                    k: p.detach().clone() for k, p in self.params.items()
                }
            else:
                torch._foreach_lerp_(
                    list(self.values[label].values()),
                    list(self.params.values()),
                    weight,
                )

    def restore(self, values, step):
        self.count = sum(i <= step for i in self.settings["swa_steps"])
        names = set()
        if step > self.settings["start"]:
            names.add("ema")
        if self.count:
            names.add("swa")
        if names != set(values):
            raise ValueError("Wrong restart averages")
        for k, avg in values.items():
            if avg.keys() != self.params.keys():
                raise ValueError("Wrong parameter names")
            self.values[k] = {key: v.to(self.params[key]) for key, v in avg.items()}


def narrow(ctx, arm, device):
    model, opt, plan, old = tail.prepare(ctx, "joint", device)
    seed = ctx[-1]["seed"]
    offset = 0
    source = old["parent"]
    if arm in ("base", "flat"):
        offset = old["fork"]
        source = tail.load_fork(
            tail.ROOT / "joint" / str(seed) / "prefix",
            tail.parameters(old, "prefix", plan),
            model,
            opt,
        )
    warm = ctx[3][: job.base.schedules()[seed][0][0]]
    meta = dict(
        offset=offset,
        parent=source,
        width=96,
        warm_sha=job.train.plan_digest(warm),
        warm_steps=len(warm),
        warm_pairs=sum(len(batch[1]) for batch in warm),
    )
    return model, opt, plan, meta


def configuration(ctx, arm, model, plan, meta):
    n = len(plan)
    common = ctx[-1]
    return dict(
        seed=common["seed"],
        arm=arm,
        protocol=common["protocol_sha256"],
        stats=common["stats_sha256"],
        source_plan=common["schedule_sha256"],
        script=job.train.digest(__file__),
        schedule_script=job.train.digest(tail.__file__),
        trainer=job.train.digest(job.__file__),
        sources=common["sources"],
        initial=job.rf.old.state_digest(model),
        plan=job.train.plan_digest(plan),
        steps=n,
        pairs=sum(len(item[1]) for item in plan),
        decay=DECAYS[arm],
        average=averaging(n),
        last_multiplier=schedule(arm, n, n),
        parameters=sum(p.numel() for p in model.parameters()),
        **meta,
    )


def fit(ctx, model, opt, plan, cfg, dest, device):
    n = cfg["steps"]
    latest = dest / "latest.pt"
    start = cfg["offset"]
    averages = Averages(model, cfg["average"])
    seconds = 0.0
    if latest.exists():
        cp = torch.load(latest, map_location="cpu", weights_only=True)
        if cp["config"] != cfg or not start <= cp["step"] <= n:
            raise ValueError("Wrong restart")
        model.load_state_dict(cp["model"])
        opt.load_state_dict(cp["optimizer"])
        start = cp["step"]
        seconds = cp["seconds"]
        averages.restore(cp["averages"], start)
    tick = time.monotonic()
    print("Begin", cfg["arm"], cfg["seed"], start, n, cfg["pairs"], flush=True)
    model.train()
    for step in range(start + 1, n + 1):
        rate = schedule(cfg["arm"], step, n)
        for g in opt.param_groups:
            g["lr"] = rate * g["base_lr"]
        loss, norm = job.train.train_step(
            model, opt, ctx[0], plan[step - 1], device, job.rf.MAX_FRAMES
        )
        if not math.isfinite(loss + norm):
            raise FloatingPointError(step)
        averages.update(step)
        if step in (start + 1, n, cfg["average"]["start"] + 1) or step % 250 == 0:
            seconds += time.monotonic() - tick
            print(
                "Step",
                step,
                n,
                round(loss, 6),
                round(norm, 4),
                round(seconds, 1),
                flush=True,
            )
            job.train.save_file(
                latest,
                lambda p: torch.save(
                    dict(
                        config=cfg,
                        step=step,
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        averages=averages.values,
                        seconds=seconds,
                    ),
                    p,
                ),
            )
            tick = time.monotonic()
    if averages.count != 16:
        raise ValueError("Incomplete SWA")
    # Preserve the exact final model and optimizer in latest.pt before evaluating.
    sha = job.train.digest(latest)
    for kind in OUTPUTS:
        path = dest / kind
        path.mkdir(exist_ok=True)
        params = dict(cfg, output=kind, trajectory=sha)
        if job.check(path, params):
            continue
        if kind != "last":
            model.load_state_dict({**model.state_dict(), **averages.values[kind]})
        job.finish(ctx, model, path, params, time.monotonic(), {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("arm", choices=DECAYS)
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    gib = 11 if args.arm == "wide" else 8
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, gib * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    dest = ROOT / args.arm / str(args.seed)
    with job.lock(dest):
        if args.regenerated:
            from scripts.cnn_sv35_seed_host import RegeneratedCache

            with patch.object(job.p4, "ChartCache", RegeneratedCache):
                ctx = job.base.prepare(args.seed)
        else:
            ctx = job.base.prepare(args.seed)
        if args.arm == "wide":
            from scripts.cnn_sv35_opt_wide_run import prepare

            model, opt, plan, meta = prepare(ctx, dest, job.DEVICE, train=True)
        else:
            model, opt, plan, meta = narrow(ctx, args.arm, job.DEVICE)
        set_decay(opt, DECAYS[args.arm])
        cfg = configuration(ctx, args.arm, model, plan, meta)
        fit(ctx, model, opt, plan, cfg, dest, job.DEVICE)
        print("Finished", args.arm, args.seed, flush=True)


if __name__ == "__main__":
    main()
