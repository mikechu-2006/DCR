"""Can a frozen H60 token linearly reconstruct its two 100 Hz input frames?

Uses only the train and val input rasters. The targets are the model inputs
(including Gaussian smoothing), not the exact onset or release timestamps.
The saved report contains aggregate metrics and file digests only.
With --neighbors, compare one and three adjacent tokens on identical
interior targets. The separate report leaves the all-token run untouched.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1" if var == "OPENBLAS_NUM_THREADS" else "2"

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4
from scripts import cnn_sv35_nocap_train as exp, cnn_sv35_train as base

OUT = p4.RUN_DIR / "khead" / "phase_decode.json"
NEIGHBORS = OUT.with_name("phase_neighbors.json")
SAMPLE_SEED = 6020
SIZES = {"train": 32, "val": 16}
FRAMES = (6000, 12000)
RIDGES = (1e-3, 1e-5)
STAGES = ("stem", "block6", "attention", "block12")
TARGETS = ("even", "odd", "even_minus_odd")
KINDS = ("onset", "hold", "release")


def load_net(seed, stats):
    folder = p4.RUN_DIR / "old90/Old90" / str(seed)
    info = json.loads((folder / "result.json").read_text())
    digest = exp.train.digest(folder / "final.pt")
    cfg = info["config"]
    if (digest != info["files"]["final.pt"] or cfg["protocol"] != p4.PROTOCOL
            or cfg["seed"] != seed or cfg["budget_arm"] != "Old90" or cfg["arm"] != "H60"
            or cfg["stats"] != exp.train.digest(base.moments.STATS)):
        raise ValueError("Unexpected Old90 checkpoint or statistics")
    checkpoint = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    if checkpoint["config"] != cfg:
        raise ValueError("Mismatched model configuration")
    net = base.NoSV("H60", seed, stats)
    exp.attach(net, "B")
    exp.attach(net, "U")
    net.load_state_dict(checkpoint["model"])
    return net.eval(), digest


@torch.inference_mode()
def extract(net, cache, ids):
    """Read one whole chart at a time and omit any last incomplete frame pair."""
    modules = (net.local.norm, net.local.blocks[5], net.attention, net.local.blocks[11])
    rows = {key: [] for key in (*STAGES, "target", "interior")}
    hidden = {}
    hooks = []
    for key, module in zip(STAGES, modules, strict=True):
        def save(_module, _input, output, stage=key):
            hidden[stage] = output[0]
        hooks.append(module.register_forward_hook(save))
    try:
        for bid in ids:
            x, _, p, lengths = cache.batch([int(bid)])
            n = lengths.item() // 2
            if n < 3:
                raise ValueError("Three complete tokens needed for the neighborhood probe")
            # Mark both boundaries before concatenating charts. An odd last frame
            # never supplies either a target or a neighboring token.
            interior = np.ones(n, dtype=bool)
            interior[[0, -1]] = False
            rows["interior"].append(interior)
            hidden.clear()
            # OD enters only after the last feature hook and cannot affect these targets.
            net(x, torch.zeros(1), p, lengths)
            for key in STAGES:
                rows[key].append(hidden[key][:n].numpy())
            even = x[0, :12, :2*n:2].T.numpy()
            odd = x[0, :12, 1:2*n:2].T.numpy()
            rows["target"].append(np.column_stack((even, odd, even - odd)))
    finally:
        for handle in hooks:
            handle.remove()
    return {key: np.concatenate(values) for key, values in rows.items()}


def fit(train, val):
    """Standardize each feature on train. Fit an intercept and ridge slopes."""
    y, target = train["target"].astype(float), val["target"].astype(float)
    denom = np.sum((target - target.mean(0))**2, axis=0)
    if not np.all(denom > 0):
        raise ValueError("Constant validation target")
    result = {}
    for stage in STAGES:
        x, v = train[stage].astype(float), val[stage].astype(float)
        mu, sd = x.mean(0), x.std(0)
        x, v = (x - mu) / sd, (v - mu) / sd
        gram, rhs = x.T @ x, x.T @ (y - y.mean(0))
        result[stage] = {}
        for ridge in RIDGES:
            coef = np.linalg.solve(gram + ridge * len(x) * np.eye(96), rhs)
            pred = v @ coef + y.mean(0)
            r2 = 1 - np.sum((pred - target)**2, axis=0) / denom
            # R² per lane, then equal weight over four lanes of each kind.
            result[stage][str(ridge)] = r2.reshape(3, 3, 4).mean(axis=2)
    return result


def neighborhood_stats(data, stage):
    """Sufficient statistics for linear models at three positions, in small chunks."""
    features, target = data[stage], data["target"]
    where = np.flatnonzero(data["interior"])
    gram = np.zeros((288, 288))
    rhs = np.zeros((288, 36))
    total = np.zeros(288)
    mean = target[where].mean(axis=0, dtype=np.float64)
    for start in range(0, len(where), 4096):
        index = where[start:start + 4096]
        x = features[index[:, None] + np.array([-1, 0, 1])].reshape(-1, 288).astype(float)
        gram += x.T @ x
        rhs += x.T @ (target[index] - mean)
        total += x.sum(axis=0)
    mu = total / len(where)
    gram -= np.outer(mu, total)
    sd = np.sqrt(gram.diagonal() / len(where))
    return gram / sd[:, None] / sd, rhs / sd[:, None], mu, sd, mean, len(where)


def compare_interiors(train, val):
    """Both models use only tokens having two complete within-chart neighbors."""
    result = {name: {} for name in ("center", "neighbors")}
    where = np.flatnonzero(val["interior"])
    target = val["target"][where].astype(float)
    denom = np.sum((target - target.mean(0))**2, axis=0)
    if not np.all(denom > 0):
        raise ValueError("Constant validation target")
    for stage in STAGES:
        gram, rhs, mu, sd, mean, n = neighborhood_stats(train, stage)
        slopes = {}
        for name, view in (("center", slice(96, 192)), ("neighbors", slice(None))):
            g = gram[view, view]
            for ridge in RIDGES:
                slopes[name, ridge] = view, np.linalg.solve(g + ridge*n*np.eye(len(g)), rhs[view])
        errors = {key: np.zeros(36) for key in slopes}
        for start in range(0, len(where), 4096):
            index = where[start:start + 4096]
            x = val[stage][index[:, None] + np.array([-1, 0, 1])].reshape(-1, 288)
            z = (x - mu) / sd
            y = val["target"][index] - mean
            for key, (view, coef) in slopes.items():
                errors[key] += np.sum((z[:, view] @ coef - y)**2, axis=0)
        for (name, ridge), err in errors.items():
            r2 = 1 - err / denom
            result[name].setdefault(stage, {})[str(ridge)] = r2.reshape(3, 3, 4).mean(axis=2)
    return result


def summarize(results):
    return {
        stage: {str(r): np.mean([row[stage][str(r)] for row in results], axis=0)
                for r in RIDGES} for stage in STAGES
    }


def main(neighbors=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cache = p4.ChartCache()
    table = p4.chart_table().sort_index()
    stats = json.loads(base.moments.STATS.read_text())
    if stats["channels"][:12] != [f"{kind}_{i}" for kind in KINDS for i in range(4)]:
        raise ValueError("Unexpected raster order")
    report = dict(protocol=p4.PROTOCOL, script=exp.train.digest(Path(__file__)),
                  frames=FRAMES, sample_seed=SAMPLE_SEED, sample={}, checkpoints={},
                  targets=TARGETS, columns=KINDS, ridge=RIDGES, r2_by_seed={})
    ids = {}
    for split, size in SIZES.items():
        pool = [i for i in table.index[table.split == split] if FRAMES[0] <= cache.frames[i] <= FRAMES[1]]
        ids[split] = np.random.default_rng(SAMPLE_SEED).choice(pool, size, replace=False)
        report["sample"][split] = dict(charts=size, tokens=sum(cache.frames[i] // 2 for i in ids[split]),
                                       digest=hashlib.sha256(ids[split].astype("<i8").tobytes()).hexdigest())
    if neighbors:
        report["offsets"] = dict(center=[0], neighbors=[-1, 0, 1])
        for row in report["sample"].values():
            row["interior_tokens"] = row["tokens"] - 2*row["charts"]
    results = []
    for seed in range(3):
        net, digest = load_net(seed, stats)
        report["checkpoints"][seed] = digest
        trainer = compare_interiors if neighbors else fit
        result = trainer(extract(net, cache, ids["train"]), extract(net, cache, ids["val"]))
        results.append(result)
        for name, values in (result if neighbors else {"single": result}).items():
            print(seed, name, np.round([values[k][str(RIDGES[0])][2] for k in STAGES], 4), flush=True)
    report["r2_by_seed"] = results
    report["r2_mean"] = ({key: summarize([row[key] for row in results]) for key in results[0]}
                         if neighbors else summarize(results))
    dest = NEIGHBORS if neighbors else OUT
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n")
    tmp.replace(dest)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neighbors", action="store_true")
    main(parser.parse_args().neighbors)
