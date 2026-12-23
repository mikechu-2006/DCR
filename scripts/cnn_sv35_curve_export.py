"""Frozen L threshold scans using already staged inputs. No evaluation labels required.

Run from repo root with python -Bu - 0 < scripts/cnn_sv35_curve_export.py > seed0.npz
"""

import io
import sys

import numpy as np
import pandas as pd
import torch

from scripts import cnn_sv35_nocap_train as exp
from dcr.cnn_history import square_threshold

GRID = (
    0.1,
    0.15,
    0.2,
    0.25,
    0.275,
    0.3,
    0.325,
    0.35,
    0.375,
    0.4,
    0.425,
    0.45,
    0.475,
    0.5,
    0.55,
    0.6,
    0.7,
    0.8,
    1.0,
)
OUT = exp.p4.RUN_DIR / "old90/curve"
ANCHOR = GRID.index(0.4)


def folder(seed):
    return exp.ROOT / "budget/L/0" if seed == 0 else exp.p4.RUN_DIR / f"old90/L/{seed}"


def curve(r, p, shift):
    roots = [square_threshold(r, p, delta=a**2)[0] for a in GRID]
    d = roots[ANCHOR]
    excess = (r - d[:, None]).relu()
    mass = p.sum(1)
    k = 0.08 * mass / (p * excess).sum(1)
    active = (p * (excess > 0)).sum(1) / mass
    return torch.stack([k, active, *(x + shift for x in roots)], dim=1)


@torch.inference_mode()
def export(seed):
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 6 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    path = folder(seed)
    stats = exp.job.read(exp.base.moments.STATS)
    info = exp.job.read(path / "result.json")
    digest = exp.train.digest(path / "final.pt")
    if (
        digest != info["files"]["final.pt"]
        or exp.train.digest(exp.base.moments.STATS) != info["config"]["stats"]
    ):
        raise ValueError("Changed checkpoint or stats")
    net = exp.base.NoSV("H60", seed, stats)
    for arm in ("B", "U"):
        exp.attach(net, arm)
    ck = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
    if (
        ck["config"] != info["config"]
        or ck["config"]["budget_arm"] != "L"
        or ck["config"]["seed"] != seed
    ):
        raise ValueError("Different arm/seed")
    net.load_state_dict(ck["model"])
    net.to(device).eval()
    charts = exp.p4.chart_table().sort_index()
    od = (charts.od - stats["scaler"]["mean"]) / stats["scaler"]["std"]
    cache = exp.job.rf.old.Inputs(exp.Notes(), od.astype(np.float32).to_dict())
    data = dict(grid=np.array(GRID), seed=seed, model=digest)
    for part in ("val", "test"):
        ids = charts.index[charts.split == part].tolist()
        rows = {}
        for group in exp.train.groups(ids, cache.frames, exp.job.rf.MAX_FRAMES):
            x, z, p, n = cache.batch(group)
            p = p.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                d, aux = net(x.to(device), z, p, n.to(device), return_details=True)
            result = curve(aux["r"], p, aux["shift"])
            torch.testing.assert_close(d, result[:, 2 + ANCHOR], rtol=0, atol=0)
            rows.update(zip(group, result.cpu().numpy(), strict=True))
        result = np.array([rows[i] for i in ids])
        ref = (
            pd.read_csv(path / f"{part}_scores.csv", float_precision="round_trip")
            .set_index("beatmap_id")
            .loc[ids]
        )
        np.testing.assert_array_equal(result[:, 2 + ANCHOR], ref.score.to_numpy())
        data[part + "_ids"] = np.asarray(ids)
        data[part] = result
        print(
            "verified",
            seed,
            part,
            len(ids),
            torch.cuda.max_memory_allocated(),
            file=sys.stderr,
            flush=True,
        )
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    sys.stdout.buffer.write(buf.getvalue())


if __name__ == "__main__":
    export(int(sys.argv[1]))
