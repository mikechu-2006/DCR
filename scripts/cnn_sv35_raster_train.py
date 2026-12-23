"""Paired P4/SV35 S -> H60 runs with phase, interpolation and reflection controls.

Code bits in order are jitter, soft input, shared-weight mirror. Use e.g.
python -B scripts/cnn_sv35_raster_train.py 111 0 --archive events.npz
Only training records and full validation outcomes are used.
"""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_sv35_mirror import MirrorNoSV  # noqa: E402
from dcr.cnn_sv35_raster import RasterCache  # noqa: E402
from scripts import cnn_sv35_seed_tail as tail  # noqa: E402

job = tail.job
base, train, p4 = job.base, job.train, job.p4
OUTPUT = p4.RUN_DIR / "raster"
CODES = tuple(f"{i:03b}" for i in range(8))
# Identical groups and gradient replay decisions in all arms, including 2-view.
MAX_FRAMES = 240000


def prepare(code, seed, archive):
    if code not in CODES or seed not in range(3):
        raise ValueError("Unknown raster intervention or seed")
    stats = job.read(base.moments.STATS)
    if stats["protocol_sha256"] != train.digest(p4.SPLIT_INFO):
        raise ValueError("Wrong SV35 protocol")
    charts = p4.chart_table()
    z = charts.loc[charts.split.eq("train"), "od"].to_numpy(float)
    scaler = stats["scaler"]
    if (len(z) != scaler["charts"] or abs(z.mean() - scaler["mean"]) > 1e-12
            or abs(z.std() - scaler["std"]) > 1e-12):
        raise ValueError("Mismatched OD scaler")
    od = ((charts.od - scaler["mean"]) / scaler["std"]).astype(np.float32)
    jitter, soft, mirror = [bit == "1" for bit in code]
    cache = RasterCache(archive=archive, seed=seed, jitter=jitter, soft=soft)
    plan = p4.training_plan(seed)
    for steps, views in base.schedules()[seed]:
        if sum(len(row[1]) for row in plan[:steps]) != views:
            raise ValueError("Unexpected sample count")
    sources = [
        "dcr/cnn_sv35_mirror.py", "dcr/cnn_sv35_raster.py", "dcr/cnn_p4.py",
        "dcr/cnn_history.py", "dcr/cnn_history_train.py", "dcr/cnn_history_data.py",
        "dcr/cnn_rf.py", "dcr/cnn_rf_attention.py", "scripts/cnn_sv35_train.py",
        "scripts/cnn_sv35_seed_train.py", "scripts/cnn_sv35_seed_tail.py",
        "scripts/cnn_sv35_seed_lr.py", "scripts/cnn_sv35_raster_train.py",
        "scripts/cnn_input_train.py", "scripts/cnn_rf_train.py",
    ]
    common = dict(
        protocol=p4.PROTOCOL, code=code, seed=seed, jitter=jitter, soft=soft,
        mirror=mirror, soft_pool=False, phase_ms=20 if jitter else 1,
        sources={name: train.digest(p4.ROOT / name) for name in sources},
        stats=train.digest(base.moments.STATS), events=train.digest(archive),
        precision="bf16", max_frames=MAX_FRAMES, schedule=train.plan_digest(plan),
        od_input="head", sv=False, power=2, scale=job.rf.SCALE, objective="bt",
    )
    return job.rf.old.Inputs(cache, od.to_dict()), p4.evaluation("val"), None, plan, stats, common


def build(ctx, stage, warm=None):
    _, _, _, full, stats, common = ctx
    seed = common["seed"]
    start = base.schedules()[seed][0][0]
    joint = stage == "joint"
    if stage not in ("warm", "joint") or joint != (warm is not None):
        raise ValueError("Joint stage needs the corresponding S weights")
    plan = full[start:] if joint else full[:start]
    cls = MirrorNoSV if common["mirror"] else base.NoSV
    model = cls("H60" if joint else "S", seed, stats)
    cfg = dict(common, stage=stage, offset=start if joint else 0,
               plan=train.plan_digest(plan), steps=len(plan),
               views=sum(len(row[1]) for row in plan), end_lr=0.01 if joint else 0.1,
               parameters=sum(p.numel() for p in model.parameters()))
    if joint:
        path, warm_cfg = warm
        if (not job.check(path, warm_cfg) or warm_cfg["stage"] != "warm"
                or any(warm_cfg.get(k) != v for k, v in common.items())):
            raise ValueError("Wrong warm stage")
        ck = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
        if ck["config"] != warm_cfg:
            raise ValueError("Mismatched S checkpoint")
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        if unexpected or set(missing) != {"attention." + k for k in model.attention.state_dict()}:
            raise ValueError("Only the attention block can be new")
        cfg["warm"] = train.digest(path / "final.pt")
        cfg["attention"] = job.rf.old.state_digest(model.attention)
    cfg["initial"] = job.rf.old.state_digest(model)
    return model, cfg, plan


@contextmanager
def schedule(cache, plan, cfg):
    """Stable offsets across replay and restart. All probes use phase zero."""
    absolute = {id(item): cfg["offset"] + i for i, item in enumerate(plan)}
    if len(absolute) != len(plan):
        raise ValueError("Repeated batch object")
    original_step = train.train_step
    original_lr = train.multiplier

    def step(model, opt, inputs, item, device, max_frames):
        cache.set_step(absolute[id(item)])
        try:
            return original_step(model, opt, inputs, item, device, max_frames)
        finally:
            cache.set_step(None)

    def multiplier(i, n):
        if cfg["stage"] == "joint":
            return tail.rate("joint", "lower", i, n)
        return original_lr(i, n)

    with (patch.object(train, "train_step", step),
          patch.object(train, "multiplier", multiplier),
          patch.object(job.rf, "MAX_FRAMES", MAX_FRAMES)):
        yield


def run(code, seed, archive):
    root = OUTPUT / code / str(seed)
    with job.lock(root):
        ctx = prepare(code, seed, archive)
        warm = None
        for stage in ("warm", "joint"):
            folder = root / stage
            folder.mkdir(exist_ok=True)
            model, cfg, plan = build(ctx, stage, warm)
            if not job.check(folder, cfg):
                model.to(job.DEVICE)
                opt = train.optimizer_for(model, stage)
                with schedule(ctx[0].cache, plan, cfg):
                    job.fit(ctx, model, opt, folder, cfg, plan, include_train=False)
                del opt
            if not job.check(folder, cfg):
                raise RuntimeError(f"Incomplete {folder}")
            print("Verified", code, seed, stage, job.read(folder / "result.json")["val"], flush=True)
            warm = folder, cfg
            del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=CODES)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("--archive", type=Path, default=Path("events.npz"))
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1., 9 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    run(args.code, args.seed, args.archive)
