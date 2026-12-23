"""Four C2 arms paired to the original SV35 length M and H60 runs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_sv35_c2 import C2NoSV
from dcr.cnn_sv35_raster import RasterCache, rasterize
from scripts import cnn_sv35_seed_train as job

base, train, p4 = job.base, job.train, job.p4
OUTPUT = p4.RUN_DIR / "equiv"
CODES = ("MC", "HC", "MT", "HT")
EVENTS = "ab751f4984e47f4cf55dadf6113dfc230a8afa355daa8c30f872ceab80668fd2"


class HardCache(RasterCache):
    """Memoize only the twelve active channels. Both views use the original p."""

    def __init__(self, archive):
        super().__init__(archive=archive)
        self.memo = {}

    def batch(self, ids):
        lengths = np.array([self.frames[i] for i in ids], dtype=np.int64)
        width = (int(lengths.max()) + 19) // 20 * 20
        x = np.zeros((len(ids), 20, width), np.float32)
        p = np.zeros((len(ids), width // 2), np.float32)
        for j, key in enumerate(ids):
            n = lengths[j]
            u = (n + 1) // 2
            if key not in self.memo:
                a = np.zeros((12, n), np.float32)
                mass = np.zeros(u, np.float32)
                rasterize(self.events(key), a, mass)
                if mass.sum() != self.notes[key]:
                    raise ValueError("Onset mismatch")
                self.memo[key] = a, mass
            x[j, :12, :n], p[j, :u] = self.memo[key]
        return torch.from_numpy(x), None, torch.from_numpy(p), torch.from_numpy(lengths)


def prepare(code, seed, archive):
    if code not in CODES or seed not in range(3) or train.digest(archive) != EVENTS:
        raise ValueError("Unexpected code, seed or event archive")
    stats = job.read(base.moments.STATS)
    if stats["protocol_sha256"] != train.digest(p4.SPLIT_INFO):
        raise ValueError("Mismatched protocol")
    charts = p4.chart_table()
    z = charts.loc[charts.split.eq("train"), "od"].to_numpy(float)
    scaler = stats["scaler"]
    if (len(z) != scaler["charts"] or abs(z.mean() - scaler["mean"]) > 1e-12
            or abs(z.std() - scaler["std"]) > 1e-12):
        raise ValueError("Wrong OD standardization")
    od = ((charts.od - scaler["mean"]) / scaler["std"]).astype(np.float32)
    sources = [
        "dcr/cnn_sv35_c2.py", "dcr/cnn_sv35_raster.py", "dcr/cnn_p4.py", "dcr/cnn_history.py",
        "dcr/cnn_history_train.py", "dcr/cnn_history_data.py", "dcr/cnn_history_eval.py",
        "dcr/cnn_rf.py", "dcr/cnn_rf_attention.py", "scripts/cnn_sv35_train.py",
        "scripts/cnn_sv35_seed_train.py", "scripts/cnn_sv35_equiv_train.py",
        "scripts/cnn_input_train.py", "scripts/cnn_rf_train.py", "scripts/master_table_fixed180.py",
    ]
    relative = code.endswith("T")
    if relative:
        from dcr.cnn_sv35_relative import EventCache
        sources.append("dcr/cnn_sv35_relative.py")
        cache = EventCache(archive)
    else:
        cache = HardCache(archive)
    plan = p4.training_plan(seed)
    for steps, views in base.schedules()[seed]:
        if sum(len(row[1]) for row in plan[:steps]) != views:
            raise ValueError("Mismatched paired plan")
    common = dict(
        protocol=p4.PROTOCOL, code=code, seed=seed, c2=True, relative=relative,
        sources={key: train.digest(p4.ROOT / key) for key in sources},
        stats=train.digest(base.moments.STATS), events=EVENTS,
        precision="bf16", max_frames=job.rf.MAX_FRAMES, schedule=train.plan_digest(plan),
        od_input="head", sv=False, power=2, scale=job.rf.SCALE, objective="bt", end_lr=.1,
    )
    return job.rf.old.Inputs(cache, od.to_dict()), p4.evaluation("val"), None, plan, stats, common


def build(ctx, stage, warm=None):
    _, _, _, full, stats, common = ctx
    seed, code = common["seed"], common["code"]
    cut = base.schedules()[seed][0][0]
    joint = stage == "joint"
    if stage not in ("warm", "joint") or joint != (warm is not None):
        raise ValueError("Joint stage needs its own matching warm weights")
    plan = full[cut:] if joint else full[:cut]
    arm = "M" if code[0] == "M" else ("H60" if joint else "S")
    cls = C2NoSV
    if common["relative"]:
        from dcr.cnn_sv35_relative import RelativeNoSV
        cls = RelativeNoSV
    model = cls(arm, seed, stats)
    cfg = dict(common, stage=stage, arm=arm, offset=cut if joint else 0,
               plan=train.plan_digest(plan), steps=len(plan), views=sum(len(x[1]) for x in plan),
               parameters=sum(p.numel() for p in model.parameters()))
    if joint:
        path, warm_cfg = warm
        if (not job.check(path, warm_cfg) or warm_cfg["stage"] != "warm"
                or any(warm_cfg.get(k) != v for k, v in common.items())):
            raise ValueError("Mismatched warm run")
        ck = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
        if ck["config"] != warm_cfg:
            raise ValueError("Mismatched warm checkpoint")
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        expected = set() if arm == "M" else {"attention." + k for k in model.attention.state_dict()}
        if unexpected or set(missing) != expected:
            raise ValueError("Unexpected difference at warm insertion")
        cfg["warm"] = train.digest(path / "final.pt")
    cfg["initial"] = job.rf.old.state_digest(model)
    return model, cfg, plan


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
                print("Starting", code, seed, stage, cfg["arm"], cfg["parameters"], cfg["views"], flush=True)
                model.to(job.DEVICE)
                opt = train.optimizer_for(model, stage)
                original = train.train_step
                tick = time.monotonic()
                i = 0

                def logged(*args, **kwargs):
                    nonlocal i, tick
                    result = original(*args, **kwargs)
                    i += 1
                    if i in (1, 10) or i % 100 == 0:
                        now = time.monotonic()
                        print("Batch", i, "loss", round(result[0], 6), "norm", round(result[1], 4),
                              "peakGiB", round(torch.cuda.max_memory_allocated() / 2**30, 2),
                              "elapsed", round(now - tick, 2), flush=True)
                    return result

                with patch.object(train, "train_step", logged):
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
        min(1., 14 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    run(args.code, args.seed, args.archive)
