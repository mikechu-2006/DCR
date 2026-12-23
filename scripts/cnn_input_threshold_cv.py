"""P4 validation-only readout scan for frozen no-Kiai, no-OD CNNs."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations_with_replacement
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_context_summary as base  # noqa: E402
from scripts.cnn_history_pool_groups import FOLD_SEED  # noqa: E402

OUTPUT = base.data.RUN_DIR / "threshold_no_kiai"
FEATURES = base.data.RUN_DIR / "val_features.csv"
FEATURES_SHA256 = "d6492f3dde39a0f43550ef63010778cc07336def1e12a61534aad27485c78915"
REFS = ("p2_0.1", "p2_0.2")


def read_grid(paths, ids):
    tables = []
    for path in paths:
        table = pd.read_csv(path, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
        if sorted(table.index) != ids or not np.isfinite(table.to_numpy(dtype=float)).all():
            raise ValueError(f"{path}: expected finite P4 validation scores")
        names = set(table.columns)
        if not {*REFS, "mean"} <= names or (tables and names != set(tables[0].columns)):
            raise ValueError(f"{path}: inconsistent score grid or missing references")
        levels = [float(k.removeprefix("p2_")) for k in names - {"mean"} if k.startswith("p2_")]
        if len(set(levels)) != len(names) - 1 or not all(np.isfinite(x) and x > 0 for x in levels):
            raise ValueError(f"{path}: expected distinct positive p2 scales and mean")
        tables.append(table.loc[ids])
    return {k: np.stack([t[k].to_numpy(dtype=float) for t in tables]) for k in tables[0]}


def verify_exports(paths, val):
    metadata = []
    for seed, path in zip(base.SEEDS, paths, strict=True):
        row = json.loads(path.with_suffix(".json").read_text())
        expected = dict(seed=seed, arm="no_kiai", training_scale=.1, split="val",
                        coverage=val.coverage, scores_sha256=base.digest(path))
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError(f"{path}: mismatched frozen scores or protocol")
        if metadata and row["precision"] != metadata[0]["precision"]:
            raise ValueError("Cannot mix inference precisions across seeds")
        metadata.append(row)
    return metadata


def blocks(val, families):
    """Each pair is held once. Fit pairs cannot touch either held mapset fold."""
    unique, inv = np.unique(families, return_inverse=True)
    fold = (np.random.default_rng(FOLD_SEED).permutation(len(unique)) % 5)[inv]
    lo = np.minimum(fold[val.ia], fold[val.ib])
    hi = np.maximum(fold[val.ia], fold[val.ib])
    seen = np.zeros_like(lo)
    for i, j in combinations_with_replacement(range(5), 2):
        held = (lo == i) & (hi == j)
        fit = (lo != i) & (lo != j) & (hi != i) & (hi != j)
        if not held.any() or not fit.any():
            raise ValueError(f"Empty block or calibration data for {i}, {j}")
        seen += held
        yield (i, j), held, fit
    if not np.all(seen == 1):
        raise ValueError("Incomplete validation pair coverage")


def calibrate(d, y, w):
    """Same positive beta bounds as fit_beta, using the monotone NLL derivative."""
    def slope(b):
        return np.sum(w * d * (expit(d * b) - y))

    if slope(1e-6) >= 0:
        return 1e-6
    if slope(1e3) <= 0:
        return 1e3
    return brentq(slope, 1e-6, 1e3)


def evaluate(val, families, grid):
    if val.split != "val":
        raise ValueError("Threshold selection requires validation records")
    candidates = sorted(set(grid) - {"mean"}, key=lambda k: float(k[3:]))

    def report(losses):
        metrics = {}
        for k, values in losses.items():
            by_seed = np.average(values, weights=val.weight, axis=1)
            metrics[k] = dict(nll=float(by_seed.mean()), by_seed=by_seed.tolist())
        ranking = sorted(candidates, key=lambda k: metrics[k]["nll"])
        return dict(best=ranking[0], ranking=ranking, metrics=metrics)

    betas = {k: [val.evaluate(dict(zip(val.ids, d)))["beta"] for d in rows] for k, rows in grid.items()}
    losses = {k: np.stack([val.losses(d, b) for d, b in zip(rows, betas[k])]) for k, rows in grid.items()}
    full = dict(report(losses), beta=betas)
    best = full["best"]
    sensitivity = {f"{best}-{ref}": base.family_sensitivity(val, (losses[best]-losses[ref]).mean(0), families)
                   for ref in REFS}
    # Post-hoc concentration check. The two sets are selected using the full difference.
    ref = "p2_0.2"
    if best != ref:
        contrast = sensitivity[f"{best}-{ref}"]
        excluded = [r["beatmapset_id"] for r in contrast["most_influential"][:2]]
        keep = ~np.isin(families[val.ia], excluded) & ~np.isin(families[val.ib], excluded)
        if keep.any():
            w = val.weight[keep]
            diff = losses[best] - losses[ref]
            fixed = np.average(diff[:, keep], weights=w, axis=1)
            refitted = {}
            for k in (best, ref):
                d = grid[k][:, val.ib[keep]] - grid[k][:, val.ia[keep]]
                b = np.array([calibrate(v, val.y[keep], w) for v in d])
                z = b[:, None] * d
                refitted[k] = np.average(np.logaddexp(0., z) - val.y[keep]*z, weights=w, axis=1)
            contrast["without_top_two"] = dict(excluded=excluded, pairs=int(keep.sum()),
                                               share=float(w.sum()/val.weight.sum()),
                                               fixed_beta_delta=fixed.tolist(),
                                               refit_delta=(refitted[best] - refitted[ref]).tolist())
    del losses
    held_losses = {k: np.full((len(base.SEEDS), len(val.y)), np.nan) for k in (*grid, "selected")}
    choices = []
    for block, held, fit in blocks(val, families):
        fit_nll, beta = {}, {}
        ia, ib, y, w = val.ia[fit], val.ib[fit], val.y[fit], val.weight[fit]
        for k, rows in grid.items():
            zs = rows[:, ib] - rows[:, ia]
            beta[k] = [calibrate(d, y, w) for d in zs]
            z = zs * np.asarray(beta[k])[:, None]
            fit_nll[k] = float(np.average(np.logaddexp(0., z) - y*z, weights=w, axis=1).mean())
        chosen = min(candidates, key=fit_nll.get)
        for k, rows in grid.items():
            z = (rows[:, val.ib[held]] - rows[:, val.ia[held]]) * np.asarray(beta[k])[:, None]
            held_losses[k][:, held] = np.logaddexp(0., z) - val.y[held]*z
        held_losses["selected"][:, held] = held_losses[chosen][:, held]
        choices.append(dict(block=block, fit_pairs=int(fit.sum()), held_pairs=int(held.sum()),
                            chosen=chosen, fit_nll=fit_nll, beta=beta))
    cv = dict(report(held_losses), fold_seed=FOLD_SEED, blocks=choices,
              choices=dict(Counter(row["chosen"] for row in choices)))
    return dict(full_validation=full, family_sensitivity=sensitivity, mapset_cv=cv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    val = base.validation_set(base.development_rows())
    if base.digest(FEATURES) != FEATURES_SHA256:
        raise ValueError("Expected the pinned P4 validation mapset table")
    lengths = pd.read_csv(FEATURES, usecols=["n_frames"]).n_frames.to_numpy()
    _, families = base.validation_features(val, lengths, FEATURES)
    paths = [args.run_dir / f"seed_{s}.csv" for s in base.SEEDS]
    exports = verify_exports(paths, val)
    result = evaluate(val, families, read_grid(paths, val.ids))
    result.update(split="val", coverage=val.coverage, seeds=base.SEEDS,
                  features_sha256=FEATURES_SHA256, split_sha256=base.digest(base.data.SPLIT),
                  exports=exports)
    base.dump(args.run_dir / "threshold_cv.json", result)
    full, cv = result["full_validation"], result["mapset_cv"]
    print("Candidate  Full validation NLL  Mapset-held-out NLL")
    for k in (*full["ranking"], "mean"):
        print(f"{k:12} {full['metrics'][k]['nll']:.8f} {cv['metrics'][k]['nll']:.8f}")
    print("CV selection", cv["choices"], cv["metrics"]["selected"])


if __name__ == "__main__":
    main()
