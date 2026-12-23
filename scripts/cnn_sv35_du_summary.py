"""Development-only evaluation of the HA50 duration and uncertainty readouts.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B scripts/cnn_sv35_du_summary.py --json

Score and native fit a positive global slope per held-out family fold. Length
fits a log-linear slope to score differences using the two chart durations.
Native_length applies the same fit to the native pair logits. The secondary
96.5% subset refits on its own folds.
Intervals resample accounts, keeping the cross-fitted predictions fixed.
"""
from __future__ import annotations

import argparse
from copy import copy
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_augment_extension_summary as ext  # noqa: E402
from scripts.cnn_sv35_augment_long_summary import training_data  # noqa: E402
from scripts.cnn_sv35_calibration import CalibrationCV, fit_slope, make_folds  # noqa: E402

p4, study = ext.p4, ext.study
ROOT = ext.ROOT.parent
ARMS = ("HA", "T", "U", "TU")
SINGLE = ("score", "native", "length", "native_length")
ENSEMBLE = ("raw_mean", "logit_mean", "score_logit_mean", "raw_length")
FILES = {"val_scores.csv", "train_scores.csv", "final.pt"}


def pair_logits(score, u, a, b):
    """Symmetric positive scaling leaves single-network ordering unchanged."""
    diff = score[b] - score[a]
    if not np.any(u):
        return diff
    log_scale = .5 * (np.log(2.) - np.logaddexp(2*u[a], 2*u[b]))
    z = diff * np.exp(log_scale)
    if not np.isfinite(z).all() or not np.array_equal(np.sign(z), np.sign(diff)):
        raise ValueError("Invalid uncertainty scale")
    return z


def length_features(cv):
    t = np.log(cv.frames/18000.)
    a, b = t[cv.val.ia], t[cv.val.ib]
    return np.column_stack((np.ones(len(a)), .5*(a+b), np.abs(a-b)))


def length_params(x, diff, y, weight):
    """Match ha50_duration_probe's symmetric log(beta) fit."""
    w = weight / weight.sum()

    def objective(theta):
        z = diff * np.exp(x @ theta)
        loss = w @ (np.logaddexp(0., z)-y*z)
        gradient = x.T @ (w * (expit(z)-y) * z)
        return loss, gradient

    opt = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-8})
    if not np.isfinite(opt.fun) or not np.max(np.abs(opt.jac)) < 1e-6:
        raise ValueError(f"Duration calibration failed {opt.message}")
    return opt.x


def calibrate(cv, diff, features=None):
    ds = cv.val
    z = np.full_like(diff, np.nan, dtype=float)
    for _, fit, ev in cv.folds["family"]:
        if not len(ev):
            continue
        if np.isfinite(z[ev]).any():
            raise ValueError("Overlapping evaluation pairs")
        args = (diff[fit], ds.y[fit], ds.weight[fit])
        if features is None:
            scale = fit_slope(*args)
        else:
            theta = length_params(features[fit], *args)
            scale = np.exp(features[ev] @ theta)
        z[ev] = diff[ev] * scale
    if not np.isfinite(z).all() or not np.array_equal(np.sign(z), np.sign(diff)):
        raise ValueError("Incomplete validation coverage or invalid calibration")
    return z


def logits(cv, members):
    """Return each arm's calibrated logits. Do not pool incomplete ensembles."""
    a, b = cv.val.ia, cv.val.ib
    features = length_features(cv)
    out = {k: {} for k in SINGLE}
    for s, (score, u) in members.items():
        diff = score[b]-score[a]
        out["score"][s] = calibrate(cv, diff)
        out["length"][s] = calibrate(cv, diff, features)
        if np.any(u):
            native = pair_logits(score, u, a, b)
            out["native"][s] = calibrate(cv, native)
            out["native_length"][s] = calibrate(cv, native, features)
        else:
            out["native"][s] = out["score"][s]
            out["native_length"][s] = out["length"][s]
    if members.keys() == set(ext.SEEDS):
        raw = np.mean([members[s][0] for s in ext.SEEDS], axis=0)
        out["raw_mean"] = {None: calibrate(cv, raw[b]-raw[a])}
        out["raw_length"] = {None: calibrate(cv, raw[b]-raw[a], features)}
        out["logit_mean"] = {None: np.mean(list(out["native"].values()), axis=0)}
        out["score_logit_mean"] = {None: np.mean(list(out["score"].values()), axis=0)}
    return out


def metrics(cv, values, paired=False):
    """Average losses per matched seed. A None key denotes a single ensemble."""
    mean = np.mean([v[0] for v in values.values()], axis=0)
    accuracy = np.mean([v[1] for v in values.values()], axis=0)
    nll, duration = ext.averages(cv, mean)
    acc, duration_acc = ext.averages(cv, accuracy)
    summary = dict(duration=duration, duration_accuracy=duration_acc)
    summary.update(dict(delta=nll, accuracy_delta=acc) if paired else dict(nll=nll, accuracy=acc))
    if None not in values:
        by_seed = {s: ext.averages(cv, v[0]) for s, v in values.items()}
        summary.update(seeds=sorted(values), by_seed={s: x[0] for s, x in by_seed.items()},
                       duration_by_seed={s: x[1] for s, x in by_seed.items()},
                       accuracy_by_seed={s: float(np.average(v[1], weights=cv.val.weight))
                                         for s, v in values.items()})
    return summary, mean


def uncertainty(cv, results, deltas):
    """Bootstrap the paired NLL deltas. Retain the original global slopes."""
    ds = cv.val
    pairs = [(k, "zero") for k in deltas]
    for cell in ("all", *study.CELLS):
        mask = cv.masks[cell]
        if not mask.any():
            continue
        w = ds.weight[mask]
        values = {k: x[mask] for k, x in deltas.items()}
        values["zero"] = np.zeros_like(w)
        ci = study.account_intervals(ds.account[mask], w, values, pairs, study.DRAWS)
        loo = study.leave_family(cv.family[ds.ia[mask]], cv.family[ds.ib[mask]], w, values, pairs)
        for key, row in results.items():
            limits, sensitivity = ci[key+"-zero"], loo.get(key+"-zero")
            if cell == "all":
                row.update(account95=limits, leave_family=sensitivity)
            else:
                row.setdefault("duration_account95", {})[cell] = limits
                row.setdefault("duration_leave_family", {})[cell] = sensitivity


def analyze(cv, raw):
    ds = cv.val
    if ds.split != "val":
        raise ValueError("Validation data required")
    models, losses, paired, within = {}, {}, {}, {}
    for arm, members in raw.items():
        if not members:
            continue
        block = models[arm] = dict(seeds=sorted(members), complete=members.keys() == set(ext.SEEDS))
        for key, z in logits(cv, members).items():
            scores = {s: (np.logaddexp(0., x) - ds.y*x, ((1+np.sign(x))/2 == ds.y).astype(float))
                      for s, x in z.items()}
            losses[arm, key] = scores
            block[key] = metrics(cv, scores)[0]

    deltas, results = {}, {}

    def compare(a, b, x, y):
        left = losses.get((a, x), {})
        right = losses.get((b, y), {})
        common = left.keys() & right.keys()
        if not common:
            return
        values = {s: (left[s][0]-right[s][0], left[s][1]-right[s][1]) for s in sorted(common)}
        row, delta = metrics(cv, values, paired=True)
        name = x if x == y else f"{x}-{y}"
        target = within.setdefault(a, {}) if a == b else paired.setdefault(f"{a}-{b}", {})
        target[name] = row
        key = f"{a}:{x}-{b}:{y}"
        results[key], deltas[key] = row, delta

    for arm in models:
        for x, y in (("length", "score"), ("native", "score"), ("native", "length"),
                     ("native_length", "native"), ("native_length", "length"),
                     ("logit_mean", "raw_mean"), ("logit_mean", "score_logit_mean"),
                     ("logit_mean", "raw_length")):
            compare(arm, arm, x, y)
    for b, a in combinations(ARMS, 2):
        for mode in (*SINGLE, *ENSEMBLE):
            compare(a, b, mode, mode)
        if "U" in a:
            compare(a, b, "native", "length")
            compare(a, b, "logit_mean", "raw_length")
    if deltas:
        uncertainty(cv, results, deltas)
    duration = {k: dict(pairs=int(cv.masks[k].sum()), share=float(ds.weight[cv.masks[k]].sum()/ds.weight.sum()))
                for k in study.CELLS}
    return dict(pairs=len(ds.y), models=models, paired=paired, within=within, duration=duration)


def train_loss(train, score, u):
    _, pairs, w = train
    # Bound memory when processing all 4.9M training pairs.
    total = np.zeros(2)
    for lo in range(0, len(w), 500_000):
        part = slice(lo, lo+500_000)
        a, b, y = pairs["ia"][part], pairs["ib"][part], pairs["y"][part]
        z = score[b]-score[a]
        value = w[part] @ (np.logaddexp(0., z)-y*z)
        total[0] += value
        if np.any(u):
            native = pair_logits(score, u, a, b)
            value = w[part] @ (np.logaddexp(0., native)-y*native)
        total[1] += value
    return dict(zip(("score", "native"), (total/w.sum()).tolist(), strict=True))


def verify_files(path, variant):
    row = ext.read(path / "result.json")
    cfg = row["config"]
    if (path / "config.json").exists() and ext.read(path / "config.json") != cfg:
        raise ValueError(f"Different local and published configuration at {path}")
    if variant != "HA" and set(row["files"]) != FILES:
        raise ValueError(f"Unexpected endpoint at {path}")
    for name in FILES:
        if ext.sha(path / name) != row["files"].get(name):
            raise ValueError(f"Changed endpoint {path / name}")
    ck = ext.checkpoint(path)
    ext.verify_model(ck, cfg, row, path)
    return row, ck["model"]


def verify_control(path, source, seed, cfg):
    spec = p4.manifest()["plans"][str(seed)]
    offset, views = spec["end"]
    n = offset - spec["warm"][0]
    plan = p4.training_plan(seed, 600000)
    draws = np.r_[0, np.cumsum([len(x[1]) for x in plan])]
    if (len(plan) < offset+n or draws[offset] != views or
            ext.plan_digest(plan[:offset]) != spec["sha256"]):
        raise ValueError(f"Wrong matched batch schedule for seed {seed}")
    ext.verify_config(path, cfg, seed, 50, plan, offset, n, draws, source)
    parent = ext.read(source / "result.json")
    ext.require(parent["config"], source, stage="joint", code="HA", arm="H60", seed=seed,
                schedule=spec["sha256"], plan=ext.plan_digest(plan[spec["warm"][0]:offset]))
    ext.require(parent, source, state=cfg["initial"])
    ext.require(parent["files"], source, **{"final.pt": cfg["parent"]})


def verify_variant(arm, path, cfg, model, control, baseline, scaler):
    extra = {}
    if "T" in arm:
        extra["time_slope"] = ()
    if "U" in arm:
        extra.update({"u_head.weight": (1, 96), "u_head.bias": (1,)})
    if (model.keys() != baseline.keys() | extra.keys() or
            any(model[k].shape != shape for k, shape in extra.items()) or
            any(model[k].shape != v.shape for k, v in baseline.items())):
        raise ValueError(f"Wrong readout at {path}")
    if any(not np.isfinite(t.numpy()).all() for t in model.values()):
        raise ValueError(f"Nonfinite parameters at {path}")
    params = control["parameters"] + sum(model[k].numel() for k in extra)
    local = cfg["duration_scaler"]
    ext.require(local, path, charts=scaler["charts"])
    for key in ("mean", "std"):
        np.testing.assert_allclose(local[key], scaler[key], rtol=0, atol=1e-12)
    expected = dict(control, variant=arm, intermediate=[], milestones={}, duration_scaler=local,
                    parameters=params, objective="heteroscedastic_bt" if "U" in arm else "bt",
                    runner=control["script"], script=ext.sha(p4.ROOT / "scripts/cnn_sv35_du_train.py"))
    if cfg != expected:
        diff = sorted(k for k in cfg.keys() | expected.keys() if cfg.get(k) != expected.get(k))
        raise ValueError(f"Different continuation setup {path} {diff}")


def read_table(path, arm, ids, frames, slope, scaler):
    table = pd.read_csv(path, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    np.testing.assert_array_equal(sorted(table.index), ids)
    rows = table.loc[ids]
    np.testing.assert_array_equal(rows.n_frames, frames)
    if "split" in rows and not rows.split.eq(path.name.split("_")[0]).all():
        raise ValueError(f"Incorrect partition {path}")
    score = rows.score.to_numpy(dtype=float)
    u = rows.u.to_numpy(dtype=float) if arm != "HA" else np.zeros_like(score)
    if (not np.isfinite(score).all() or not np.isfinite(u).all() or np.any(np.abs(u) > .700001)
            or ("U" not in arm and np.any(u))):
        raise ValueError(f"Incorrect predictions {path}")
    if arm != "HA":
        z = (np.log(frames/100.)-scaler["mean"]) / scaler["std"]
        np.testing.assert_allclose(rows.time_shift, slope*z, rtol=1e-5, atol=1e-6)
    return score, u


def load(root, cv):
    raw, train_report, details = {}, {}, {}
    train = training_data()
    index = ext.read(p4.history.CACHE_DIR / "index.json")
    lookup = {i: n for sh in index["shards"] for i, n, *_ in sh["entries"]}
    frames = np.asarray([lookup[i] for i in train[0]])
    log_time = np.log(frames/100.)
    scaler = dict(mean=float(log_time.mean()), std=float(log_time.std()), charts=len(frames))
    for s in ext.SEEDS:
        control_path = root / f"extension/50/{s}"
        for arm in ARMS:
            path = control_path if arm == "HA" else root / f"readout/{arm}/{s}"
            if arm != "HA" and not all((path/f).is_file() for f in (*FILES, "result.json")):
                continue
            row, model = verify_files(path, arm)
            cfg = row["config"]
            if arm == "HA":
                verify_control(path, root / f"HA/{s}/joint", s, cfg)
                control, baseline = cfg, model
            else:
                verify_variant(arm, path, cfg, model, control, baseline, scaler)
            slope = model["time_slope"].item() if "T" in arm else 0.
            if arm != "HA":
                ext.require(row, path, time_slope=slope)
            score, u = read_table(path/"val_scores.csv", arm, cv.val.ids, cv.frames, slope, scaler)
            mapping = dict(zip(cv.val.ids, score, strict=True))
            for key, beta in (("val", None), ("unscaled", 1.)):
                for field, value in cv.val.evaluate(mapping, beta=beta).items():
                    np.testing.assert_allclose(row[key][field], value, atol=1e-9, rtol=0)
            d, u_train = read_table(path/"train_scores.csv", arm, train[0], frames, slope, scaler)
            raw.setdefault(arm, {})[s] = score, u
            train_report.setdefault(arm, {})[s] = train_loss(train, d, u_train)
            details.setdefault(arm, {})[s] = dict(
                views=cfg["total_views"], steps=cfg["steps"], offset=cfg["offset"], plan=cfg["plan"],
                checkpoint=row["files"]["final.pt"], parameters=cfg["parameters"],
                od_slope=model["od_slope"].item(), time_slope=slope, u_mean=float(u.mean()),
                u_std=float(u.std()), u_min=float(u.min()), u_max=float(u.max()),
                u_log_duration_corr=float(np.corrcoef(u, np.log(cv.frames))[0, 1]) if u.std() > 1e-12 else None,
            )
    training = {}
    for arm, members in train_report.items():
        training[arm] = {}
        for mode in ("score", "native"):
            values = {s: m[mode] for s, m in members.items()}
            training[arm][mode] = dict(nll=float(np.mean(list(values.values()))), by_seed=values)
    return raw, training, details, scaler


def summarize(root=ROOT, *, dan=True):
    cv = CalibrationCV()
    raw, training, details, scaler = load(Path(root), cv)
    data = analyze(cv, raw)
    missing = {a: sorted(set(ext.SEEDS)-raw.get(a, {}).keys()) for a in ARMS}
    data.update(protocol=p4.PROTOCOL, missing=missing, folds=ext.audit.N_FOLDS,
                fold_seed=cv.fold_seed, draws=study.DRAWS, train=training,
                train_pairs=p4.manifest()["coverage"]["train"]["pairs"],
                duration_scaler=scaler, endpoints=details)
    if dan:
        secondary = copy(cv)
        secondary.val = p4.evaluation("val", dan=True)
        if secondary.val.ids != cv.val.ids:
            raise ValueError("Different validation chart order")
        secondary.folds = {"family": list(make_folds(secondary.val, cv.family, "family", cv.fold_seed))}
        secondary.masks = study.duration_masks(secondary.val, cv.frames)
        data["dan"] = analyze(secondary, raw)
    return data


def display(out):
    print(out["protocol"], out["pairs"], "record-weighted validation pairs, missing", out["missing"])
    print("arm  seeds   score     native    length    native+L  accuracy  raw_mean   logit_mean   train(score/native)")
    for arm, model in out["models"].items():
        vals = [f"{model[k]['nll']:.6f}" for k in SINGLE]
        vals.append(f"{model['score']['accuracy']:.6f}")
        vals.extend(f"{model[k]['nll']:.6f}" if k in model else "       -" for k in ENSEMBLE[:2])
        vals.extend(f"{out['train'][arm][m]['nll']:.6f}" for m in ("score", "native"))
        print(f"{arm:<4} {len(model['seeds'])}/3   ", "  ".join(vals))
        print("     score by seed", model["score"]["by_seed"], "native", model["native"]["by_seed"])
    for name, block in out["paired"].items():
        for mode in (*SINGLE, "native-length"):
            if mode in block:
                row = block[mode]
                lo, hi = row["account95"]
                print(f"{name} {mode} delta {row['delta']:+.6f} account 95% [{lo:+.6f}, {hi:+.6f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-dan", action="store_true")
    args = parser.parse_args()
    result = summarize(args.root, dan=not args.no_dan)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)
