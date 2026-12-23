"""Can a linear probe recover log duration from frozen augmented H60 at 500k?

One forward per unaugmented train/val chart. Only aggregate diagnostics leave RAM.
Example: python -Bu scripts/cnn_sv35_length_probe.py 0 --archive events.npz
"""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_augment_extension as ext  # noqa: E402

train, job, p4 = ext.train, ext.job, ext.p4
OUT = ext.ROOT.parent / "readout/probe"
RIDGE = 1e-3
FEATURES = ("score", "before_od", "mean", "weighted", "center")


def ridge(x, y, val):
    """OLS intercept and mean squared error + RIDGE * squared coefficient norm."""
    x = np.asarray(x, dtype=np.float64)
    mu, sigma = x.mean(axis=0), x.std(axis=0)
    sigma = np.where(sigma > 1e-10, sigma, 1.0)
    z = (x - mu) / sigma
    gram = z.T @ z + len(z) * RIDGE * np.eye(z.shape[1])
    coef = np.linalg.solve(gram, z.T @ (y - y.mean()))
    return y.mean() + ((val - mu) / sigma) @ coef


def metrics(target, pred):
    """R² and MAE on natural-log seconds, plus MAE back in seconds."""
    return dict(
        r2=float(
            1 - np.sum((pred - target) ** 2) / np.sum((target - target.mean()) ** 2)
        ),
        mae_log=float(np.mean(np.abs(pred - target))),
        mae_seconds=float(np.mean(np.abs(np.exp(pred) - np.exp(target)))),
    )


def evaluate(training, validation, interior=False):
    """Use the same charts across probes. Refit within the restricted population."""

    def subset(rows):
        return rows["interior"] if interior else np.ones(len(rows["target"]), bool)

    t, v = subset(training), subset(validation)
    y, target = training["target"][t], validation["target"][v]
    if not (len(y) and len(target) and y.std() > 0 and target.std() > 0):
        raise ValueError("No variance in chart durations")
    results = {"constant": metrics(target, np.full_like(target, y.mean()))}
    for key in FEATURES:
        pred = ridge(training[key][t], y, validation[key][v])
        results[key] = metrics(target, pred)
    return dict(train_charts=len(y), val_charts=len(target), metrics=results)


def pool(h, p, w, lengths):
    """Use onset support only. Never pass note counts, indices or masks to a probe."""
    time = 2 * torch.arange(p.size(1), device=p.device)
    if (((p > 0) & (time >= lengths[:, None])) | ((w != 0) & (p <= 0))).any():
        raise ValueError("Unexpected padding or threshold support")
    if (p.sum(1) <= 0).any() or not torch.allclose(
        w.sum(1), torch.ones_like(w[:, 0]), atol=1e-5
    ):
        raise ValueError("Invalid pooling weights")
    # The center token contains the left median onset, counting chords per key.
    # Its selection has no dependence on the number of padded frames.
    j = (2 * p.cumsum(1) < p.sum(1, keepdim=True)).sum(1)
    inside = (2 * j > 3000) & (lengths - 1 - 2 * j > 3000)
    h = h.float().masked_fill((p == 0).unsqueeze(-1), 0)

    def normalized(weight):
        return F.layer_norm(torch.bmm(weight.unsqueeze(1), h).squeeze(1), (96,))

    center = h[torch.arange(len(h), device=h.device), j]
    return dict(
        mean=normalized(p / p.sum(1, keepdim=True)),
        weighted=normalized(w),
        center=F.layer_norm(center, (96,)),
        interior=inside,
    )


@torch.inference_mode()
def batch(model, inputs, ids, device):
    x, od, p, lengths = inputs.batch(ids)
    p, lengths = p.to(device), lengths.to(device)
    captured = []
    hook = model.local.head.register_forward_pre_hook(
        lambda _, args: captured.append(args[0])
    )
    try:
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            d, extra = model(x.to(device), od, p, lengths, return_details=True)
    finally:
        hook.remove()
    (h,) = captured
    features = pool(h, p, extra["w"], lengths)
    features.update(score=d[:, None], before_od=(d - extra["shift"])[:, None])
    return {k: v.cpu().numpy() for k, v in features.items()}


def extract(net, inputs, ids, folder, part, device, atol):
    """Reproduce the snapshot's original grouping and verify all aligned scores."""
    ref = pd.read_csv(
        folder / f"{part}_scores.csv", float_precision="round_trip"
    ).set_index("beatmap_id", verify_integrity=True)
    if not np.array_equal(ref.index, ids):
        raise ValueError(f"Wrong {part} chart IDs or order")
    frames = np.asarray([inputs.frames[i] for i in ids])
    np.testing.assert_array_equal(frames, ref.n_frames)
    position = {key: i for i, key in enumerate(ids)}
    arrays = {}
    seen = np.zeros(len(ids), bool)
    for group in train.groups(ids, inputs.frames, job.rf.MAX_FRAMES):
        idx = [position[i] for i in group]
        if seen[idx].any() or len(idx) != len(set(idx)):
            raise ValueError("Duplicate chart")
        data = batch(net, inputs, group, device)
        for name, values in data.items():
            if name not in arrays:
                arrays[name] = np.empty(
                    (len(ids), *values.shape[1:]), dtype=values.dtype
                )
            arrays[name][idx] = values
        seen[idx] = True
    if not seen.all() or any(not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError(f"Missing or invalid {part} features")
    arrays["target"] = np.log(frames / 100.0)
    delta = arrays["score"][:, 0] - ref.score.to_numpy()
    checks = dict(
        max_abs=float(np.max(np.abs(delta))),
        rmse=float(np.sqrt(np.mean(delta**2))),
        exact=int(np.sum(delta == 0)),
        charts=len(ids),
        atol=atol,
    )
    print(part, checks, flush=True)
    if not np.isfinite(delta).all() or checks["max_abs"] > atol:
        raise ValueError(f"Score replay mismatch for {part}: {checks}")
    return arrays, checks


def load(seed, archive):
    folder = ext.ROOT / "50" / str(seed)
    row = job.read(folder / "result.json")
    cfg = row["config"]
    plan = p4.manifest()["plans"][str(seed)]
    stats_file = ext.base.moments.STATS
    stats = job.read(stats_file)
    expected = dict(
        protocol=p4.PROTOCOL,
        code="HA",
        arm="H60",
        seed=seed,
        target=50,
        stage="extension",
        recipe="joint-lower-restart",
        prefix=plan["sha256"],
        plan=ext.MATCHED[seed],
        events=ext.aug.eq.EVENTS,
        stats=train.digest(stats_file),
        max_frames=job.rf.MAX_FRAMES,
        od_input="head",
        sv=False,
        power=2,
        scale=0.4,
        precision="bf16",
        jitter=True,
        random_mirror=True,
        c2=False,
        relative=False,
    )
    if (
        any(cfg.get(k) != v for k, v in expected.items())
        or stats["protocol_sha256"] != train.digest(p4.SPLIT_INFO)
        or train.digest(archive) != cfg["events"]
    ):
        raise ValueError("Mismatched checkpoint configuration or event archive")
    files = {
        k: train.digest(folder / k)
        for k in ("final.pt", "train_scores.csv", "val_scores.csv")
    }
    if any(row["files"][k] != v for k, v in files.items()):
        raise ValueError("Archived checkpoint or score file changed")
    ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    model = ext.base.NoSV("H60", seed, stats)
    model.load_state_dict(ck["model"])
    if (
        ck["config"] != cfg
        or job.rf.old.state_digest(model) != row["state"]
        or model.local.conv1.weight[:, 12:].count_nonzero()
        or model.field != 6001
    ):
        raise ValueError("Wrong model identity")
    # RasterCache keeps the compact event archive and rasterizes each batch once.
    cache = ext.aug.eq.RasterCache(archive=archive)
    table = p4.chart_table().loc[cache.ids]
    ids = {part: sorted(table.index[table.split.eq(part)]) for part in ("train", "val")}
    scaler = stats["scaler"]
    od = ((table.od - scaler["mean"]) / scaler["std"]).astype(np.float32)
    inputs = job.rf.old.Inputs(cache, od.to_dict())
    return model.requires_grad_(False).eval(), inputs, ids, folder, files, cfg


def run(seed, archive, atol):
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Expected finite nonnegative replay tolerance")
    net, inputs, ids, folder, files, cfg = load(seed, archive)
    net.to(job.DEVICE)
    features, checks = {}, {}
    for part in ("val", "train"):
        features[part], checks[part] = extract(
            net, inputs, ids[part], folder, part, job.DEVICE, atol
        )
    args = features["train"], features["val"]
    report = dict(
        seed=seed,
        protocol=p4.PROTOCOL,
        source=str(folder.relative_to(p4.RUN_DIR)),
        files=files,
        events=cfg["events"],
        total_views=cfg["total_views"],
        script=train.digest(__file__),
        runtime=job.runtime(),
        score_replay=checks,
        target="ln(original 100 Hz frame count / 100)",
        weighting="one per chart",
        regression="training-standardized predictors, MSE and L2, free intercept",
        ridge=RIDGE,
        features=dict(
            mean="LayerNorm of onset-weighted final hidden mean",
            weighted="LayerNorm of final hidden mean using square-threshold derivative weights",
            center="LayerNorm of final hidden at median onset by key count",
            score="original score including OD",
            before_od="square-threshold score before OD",
        ),
        restriction="Refit on charts where the center token is >30s from both edges",
        all=evaluate(*args),
        interior=evaluate(*args, interior=True),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    train.dump(OUT / f"{seed}.json", report)
    print("Verified", seed, report["all"], report["interior"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("--archive", type=Path, default=Path("events.npz"))
    parser.add_argument("--score-atol", type=float, default=1e-6)
    options = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    run(options.seed, options.archive, options.score_atol)
