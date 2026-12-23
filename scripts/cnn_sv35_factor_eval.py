"""Validation-only 2 x 2 x 3 factor study. Each network is calibrated three ways.

Run with --seed 1 for the pilot, or no arguments for seeds 0,1,2.  --partial
caches all available fits and compares only arms with every requested seed.
Column names are row.training.calibration, e.g. D.floor.sat. The "matched"
contrasts use the diagonal, "bt"/"sat"/"floor" keep calibration fixed.
"""

import argparse
import hashlib
from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4, cnn_history_train as train
from scripts import (
    cnn_sv35_ha50_link as ha,
    cnn_sv35_length as length,
    cnn_sv35_period_c_link as link,
    cnn_sv35_seed_train as job,
)

ROOT = p4.RUN_DIR / "factor50"
KINDS = ("bt", "sat", "floor")
ARMS = "ABCD"
GAPS = (0, 0.5, 1, 3, 6, np.inf)


def read_scores(path, ds, frames):
    df = pd.read_csv(path, float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True
    )
    np.testing.assert_array_equal(df.index, ds.ids)
    np.testing.assert_array_equal(df.n_frames, [frames[i] for i in ds.ids])
    return ds.vector(df.score.to_dict()), ds.vector(df.u.to_dict())


def crossfit(ds, folds, d, u, cached=None):
    """Calibrate only outside both endpoint folds; full fits are for later use."""
    if ds.split != "val":
        raise ValueError("Expected unmodified validation pairs")
    x, t = link.po.oriented(d, u, ds.ia, ds.ib, ds.y)
    params, losses = {}, {}
    for kind in KINDS:
        values = np.full(len(x), np.nan)
        fits = params[kind] = {}
        for name, ca, ev in folds:
            fit = (
                cached[kind][name]
                if cached is not None
                else link.calibrate(x[ca], t[ca], ds.weight[ca], kind)
            )
            fits[name] = fit
            if np.isfinite(values[ev]).any():
                raise ValueError("Duplicate validation comparison")
            values[ev] = link.losses(x[ev], t[ev], fit)
        if not np.isfinite(values).all():
            raise ValueError("Incomplete cross-fit")
        fits["all"] = (
            cached[kind]["all"] if cached is not None else link.calibrate(x, t, ds.weight, kind)
        )
        losses[kind] = values
    losses["acc"] = ((1 + np.sign(d[ds.ib] - d[ds.ia])) / 2 == ds.y).astype(float)
    return losses, params


def cached_fit(ds, folds, scores, path, sources, digest):
    """Cache only validation calibration parameters, keyed by input and code digests."""
    tag = dict(sources=sources, scores=digest, pairs=len(ds.y), folds=link.cv.SEED)
    row = job.read(path) if path.exists() else {}
    cache = row.get("params") if row.get("key") == tag else None
    if cache is not None and param_hash(cache) != row["hash"]:
        raise ValueError(f"Corrupt calibration cache {path}")
    values, params = crossfit(ds, folds, *scores, cache)
    if cache is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        train.dump(path, dict(key=tag, params=params, hash=param_hash(params)))
    return values, params


def param_hash(params):
    return hashlib.sha256(
        np.asarray([v for fit in params.values() for v in fit.values()], dtype="<f8").tobytes()
    ).hexdigest()


def consensus(ds, models):
    """One non-tied vote per base account and chart pair, then equal pair mass."""
    lo = np.minimum(ds.ia, ds.ib).astype(np.int64)
    hi = np.maximum(ds.ia, ds.ib).astype(np.int64)
    n = len(ds.ids)
    stride = int(ds.account.max()) + 1
    k, group = np.unique((lo * n + hi) * stride + ds.account, return_inverse=True)
    vote = np.sign(np.bincount(group, weights=(2 * ds.y - 1) * np.where(ds.ia == lo, 1, -1)))
    key, inv = np.unique(k // stride, return_inverse=True)
    sign = np.sign(np.bincount(inv, weights=vote))
    keep = (sign != 0) & (np.bincount(inv, weights=abs(vote)) >= 10)
    a, b = key[keep] // n, key[keep] % n
    result = {}

    def acc(d):
        return float(np.mean(np.sign(d[b] - d[a]) == sign[keep]))

    for model, seeds in models.items():
        singles = {seed: acc(d) for seed, d in seeds.items()}
        result[model] = dict(
            by_seed=singles,
            mean=float(np.mean(list(singles.values()))),
            ensemble=acc(np.mean(list(seeds.values()), axis=0)),
        )
    return dict(pairs=len(a), models=result)


def link_gradient(z, y, kind, shape):
    """Absolute NLL derivative w.r.t. signed, scaled margin before the link."""
    if kind == "sat":
        div = 1 + shape * abs(z)
        return abs(expit(z / div) - y) / div**2
    if kind == "bt" or shape == 0:
        return abs(expit(z) - y)
    if kind != "floor":
        raise ValueError(kind)
    s, t = expit(z), expit(-z)
    scale = 1 - 2 * shape
    p, q = shape + scale * s, shape + scale * t
    return abs(p - y) * (scale * s * t) / (p * q)


def gradient_profile(ds, masks, d, u, objective, params):
    """Checkpoint gradient under val exposure. No resampling or refitting."""
    log_beta, shape = params
    v = np.exp(2 * u)
    z = np.exp(log_beta) * (d[ds.ib] - d[ds.ia]) / np.sqrt((v[ds.ia] + v[ds.ib]) / 2)
    mass = ds.weight * link_gradient(z, ds.y, objective, shape)
    if not np.isfinite(mass).all() or mass.sum() <= 0:
        raise ValueError("Degenerate frozen gradient profile")
    parts = {
        group: dict(
            pairs=int(m.sum()),
            weight_share=float(ds.weight[m].sum() / ds.weight.sum()),
            mean_abs=float(mass[m].sum() / ds.weight[m].sum()),
            gradient_share=float(mass[m].sum() / mass.sum()),
        )
        for group, m in masks.items()
        if m.any()
    }
    np.testing.assert_allclose(sum(x["gradient_share"] for x in parts.values()), 1.0)
    return parts


def contrasts(names):
    """Signed linear contrasts. D-C-B+A measures cleaning x sampling."""
    out = {}
    rows = {arm: {arm: 1} for arm in ARMS}
    rows.update(
        {
            "B-A": dict(B=1, A=-1),
            "D-C": dict(D=1, C=-1),
            "C-A": dict(C=1, A=-1),
            "D-B": dict(D=1, B=-1),
            "D-C-B+A": dict(D=1, C=-1, B=-1, A=1),
        }
    )
    losses = {k: {k: 1} for k in KINDS}
    losses.update({f"{b}-{a}": {b: 1, a: -1} for a, b in combinations(KINDS, 2)})
    for col in (*KINDS, "matched", "acc"):
        for block, rw in rows.items():
            for kind, kw in losses.items():
                if len(rw) == len(kw) == 1:
                    continue
                terms = {
                    f"{r}.{k}.{k if col == 'matched' else col}": x * y
                    for r, x in rw.items()
                    for k, y in kw.items()
                }
                if terms.keys() <= names:
                    out[f"{col}/{block}/{kind}"] = terms
    for arm in ARMS:
        for k in KINDS:
            for a, b in combinations(KINDS, 2):
                terms = {f"{arm}.{k}.{b}": 1, f"{arm}.{k}.{a}": -1}
                if terms.keys() <= names:
                    out[f"calibration/{arm}.{k}/{b}-{a}"] = terms
    return out


def paired(ds, family, mask, values, draws=length.DRAWS):
    """Resample fixed out-of-fold losses in account blocks and delete one family."""
    keys = list(values)
    terms = contrasts(set(keys))
    w = ds.weight[mask]
    seeds = list(values[keys[0]])
    by_seed = np.array([[np.average(values[k][s][mask], weights=w) for k in keys] for s in seeds])
    means = by_seed.mean(0)
    out = dict(
        pairs=int(mask.sum()),
        share=float(w.sum() / ds.weight.sum()),
        metrics=dict(zip(keys, means.tolist())),
        by_seed={seed: dict(zip(keys, vals.tolist())) for seed, vals in zip(seeds, by_seed)},
    )
    if not terms or not draws:
        return out

    # Aggregate the 48 basic metrics once, then form paired contrasts after
    # bootstrapping. The same draws apply even to the three-way interactions.
    coeff = np.array([[v.get(k, 0) for k in keys] for v in terms.values()])
    ids = np.unique(ds.account[mask], return_inverse=True)[1]
    a, b = np.split(
        np.unique(np.r_[family[ds.ia[mask]], family[ds.ib[mask]]], return_inverse=True)[1], 2
    )
    n = int(max(a.max(), b.max())) + 1

    def keep(x):
        return x.sum() - np.bincount(a, x, minlength=n) - np.bincount(b, x * (a != b), minlength=n)

    mass = keep(w)
    if np.any(mass <= 1e-12 * w.sum()):
        raise ValueError("Too few validation families")
    blocks, loo = [np.bincount(ids, weights=w)], []
    for k in keys:
        avg = np.mean([values[k][s][mask] for s in seeds], axis=0) * w
        blocks.append(np.bincount(ids, weights=avg))
        loo.append(keep(avg) / mass)
    leave = np.array(loo).T @ coeff.T
    blocks = np.column_stack(blocks)
    rng = np.random.default_rng(length.RNG_SEED)
    samples = np.empty((draws, len(keys)))
    size = len(blocks)
    for start in range(0, draws, 100):
        count = min(100, draws - start)
        pick = rng.integers(size, size=(count, size)) + np.arange(count)[:, None] * size
        hits = np.bincount(pick.ravel(), minlength=count * size).reshape(count, size)
        totals = hits @ blocks
        samples[start : start + count] = totals[:, 1:] / totals[:, :1]
    bounds = np.quantile(samples @ coeff.T, [0.025, 0.975], axis=0)
    shifts = by_seed @ coeff.T
    out["contrasts"] = {
        name: dict(
            delta=float(shifts[:, i].mean()),
            deltas=shifts[:, i].tolist(),
            account95=bounds[:, i].tolist(),
            leave_family=[float(leave[:, i].min()), float(leave[:, i].max())],
        )
        for i, name in enumerate(terms)
    }
    return out


def evaluate(mode, frames, models, proof, sources, seeds):
    ds = p4.evaluation("val", dan=mode == "dan")
    family = p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = list(link.cv.make_folds(ds, family, "family"))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([h for _, _, h in folds])), np.arange(len(ds.y))
    )
    out = dict(calibration={}, groups={})
    values, ranking = {}, {}
    masks = dict(all=np.ones(len(ds.y), dtype=bool))
    if mode == "dan":
        masks["near"] = link.target.near_threshold(ds)
    else:
        lengths = length.duration_masks(ds, np.array([frames[i] for i in ds.ids]))
        masks.update({k: lengths[k] for k in length.CELLS})
        ref, out["reference"] = ha.load(ds, frames)
        diff = ref["ensemble"][ds.ib] - ref["ensemble"][ds.ia]
        sign = np.sign(diff * (ds.y - 0.5))
        directions = {"forward": 1, "reverse": -1, "tie": 0}
        profile_masks = {}
        for lo, hi in zip(GAPS, GAPS[1:]):
            group = f"gap_{lo}_{hi}"
            masks[group] = (abs(diff) >= lo) & (abs(diff) < hi)
            for label, direction in directions.items():
                profile_masks[f"{group}/{label}"] = masks[group] & (sign == direction)
        out["frozen_val_gradient"] = {}
    for key, entries in models.items():
        for seed, path in entries.items():
            name = f"{key}.{seed}"
            d, u = read_scores(path, ds, frames)
            cache = ROOT / "validation_cache" / f"{name}.{mode}.json"
            loss, params = cached_fit(ds, folds, (d, u), cache, sources, proof[name]["val"])
            out["calibration"][name] = params
            if mode == "full":
                out["frozen_val_gradient"][name] = gradient_profile(
                    ds, profile_masks, d, u, key.split(".")[1], proof[name]["train_link"]
                )
            print(
                mode,
                name,
                {k: round(float(np.average(v, weights=ds.weight)), 7) for k, v in loss.items()},
                flush=True,
            )
            if len(entries) == len(seeds):
                ranking.setdefault(key, {})[seed] = d
                for k, v in loss.items():
                    values.setdefault(f"{key}.{k}", {})[seed] = v
    if not values:
        return out
    if mode == "full":
        out["consensus10"] = consensus(ds, ranking)
    for group, mask in masks.items():
        if mask.any():
            out["groups"][group] = paired(
                ds, family, mask, values, length.DRAWS if group in ("all", "near") else 0
            )
    return out


def endpoints(seeds, partial):
    from scripts import cnn_sv35_factor_train as run, cnn_sv35_factor_queue as queue

    files, proof, missing = {}, {}, []
    for arm in ARMS:
        for seed in seeds:
            baseline = None
            for kind in KINDS:
                key = f"{arm}.{kind}"
                name = f"{key}.{seed}"
                folder = queue.directory((arm, seed, kind))
                if not (folder / "result.json").is_file():
                    missing.append(name)
                    continue
                row = queue.verify((arm, seed, kind))
                cfg = row["config"]
                if baseline is None:
                    meta, ref, draws = run.checked_plan(arm, seed)
                    parent = job.read(run.parent_folder(arm, seed) / "result.json")
                    pre = ref["parent"]
                    baseline = dict(
                        protocol=p4.PROTOCOL,
                        stage="extension",
                        variant="U",
                        seed=seed,
                        train_rows=meta["train"],
                        sampling_arm=meta["policy"],
                        period_rule=meta["period"],
                        factor_source=train.digest(run.__file__),
                        factor_manifest=train.digest(ROOT / "plans" / arm / "plans.json"),
                        joint_u_source=train.digest(run.joint.__file__),
                        plan=ref["digest"],
                        schedule=train.plan_digest(draws),
                        offset=pre["steps"][-1],
                        steps=len(draws),
                        total_views=pre["views"][-1] + sum(len(r[3]) for r in draws),
                        parent=parent["files"]["final.pt"],
                        parent_state=parent["state"],
                        parent_schedule=pre["digest"],
                        initial=cfg["initial"],
                        random_mirror=True,
                        jitter=True,
                        power=2,
                        od_input="head",
                        sv=False,
                    )
                    if pre["digest"] != parent["config"]["schedule"]:
                        raise ValueError(f"Mismatched parent schedule for {name}")
                if not baseline.items() <= cfg.items():
                    diff = {k for k, v in baseline.items() if cfg.get(k) != v}
                    raise ValueError(f"Unmatched extension {name}: {sorted(diff)}")
                path = folder / "val_scores.csv"
                files.setdefault(key, {})[seed] = path
                u = pd.read_csv(path, usecols=["u"], float_precision="round_trip").u.to_numpy()
                proof[name] = dict(
                    **baseline,
                    val=row["files"]["val_scores.csv"],
                    checkpoint=row["files"]["final.pt"],
                    result=train.digest(folder / "result.json"),
                    seconds=row["seconds"],
                    train_link=row["link"],
                    u_mean=float(u.mean()),
                    u_std=float(u.std()),
                    u_quantiles=np.quantile(u, [0, 0.05, 0.5, 0.95, 1]).tolist(),
                )
    if missing and not partial:
        raise FileNotFoundError(f"Missing endpoints {missing}. Use --partial for incremental fits")
    if not files:
        raise FileNotFoundError("No factor50 validation predictions available")
    return files, proof, missing


def main():
    from threadpoolctl import threadpool_limits

    if not __debug__:
        raise RuntimeError("Run with verification enabled")
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    seeds = [args.seed] if args.seed is not None else [0, 1, 2]
    files, proof, missing = endpoints(seeds, args.partial)
    sources = {
        Path(f).name: train.digest(f)
        for f in (
            __file__,
            link.__file__,
            link.cv.__file__,
            link.po.__file__,
            link.target.__file__,
            p4.__file__,
            p4.SPLIT_INFO,
            ha.__file__,
            length.__file__,
        )
    }
    result = dict(
        protocol=p4.PROTOCOL,
        split="val",
        seeds=seeds,
        missing=missing,
        sources=sources,
        proof=proof,
        fold_seed=link.cv.SEED,
        bootstrap=dict(
            unit="account",
            draws=length.DRAWS,
            seed=length.RNG_SEED,
            fixed="out-of-fold calibration and model predictions",
        ),
        train_link_fields=["log_beta", "shape"],
        calibration_fields=["beta", "epsilon", "rho"],
    )
    frames = p4.ChartCache().frames
    with threadpool_limits(1):
        for mode in ("full", "dan"):
            result[mode] = evaluate(mode, frames, files, proof, sources, seeds)
    name = "validation" + (".partial" if args.partial else "")
    if args.seed is not None:
        name += f".seed{args.seed}"
    output = ROOT / (name + ".json")
    train.dump(output, result)
    print(output, train.digest(output), flush=True)


if __name__ == "__main__":
    main()
