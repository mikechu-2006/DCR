"""Frozen P4 chart scores with a linear OD shift. No test outcomes or weight updates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_summary as rf, cnn_input_threshold_cv as cv  # noqa: E402
from scripts.cnn_dan_diagnostics import PRIOR_SETS  # noqa: E402

base = rf.base
ROOT = base.data.RUN_DIR / "rf15"
SEED = cv.FOLD_SEED
ARMS = ("no_tempo", "S", "base", "od_input")
MODES = ("mapset", "account", "in_sample")


def fit(x, dz, y, weight):
    """Same positive score scale in both arms. The OD coefficient can have either sign."""
    beta = cv.calibrate(x, y, weight)
    w = weight / weight.sum()
    features = np.stack([x, dz])
    if np.max(np.abs(dz)) == 0:
        return beta, beta, 0.

    def fun(params):
        t = params @ features
        return w @ (np.logaddexp(0., t) - y*t), features @ (w * (expit(t)-y))

    opt = minimize(fun, [beta, 0.], method="L-BFGS-B", jac=True,
                   bounds=[(1e-6, 1e3), (None, None)], options=dict(ftol=1e-14, gtol=1e-10))
    if not np.isfinite(opt.x).all() or np.max(abs(opt.jac)) > 2.e-7:
        raise ValueError((opt.message, opt.x, opt.jac))
    return beta, *opt.x


def blocks(ds, families, mode):
    if ds.split != "val" or mode not in MODES:
        raise ValueError("Only validation outcomes are allowed")
    if mode == "mapset":
        yield from cv.blocks(ds, families)
    elif mode == "account":
        unique, inv = np.unique(ds.account, return_inverse=True)
        group = (np.random.default_rng(SEED).permutation(len(unique)) % 5)[inv]
        for i in range(5):
            yield (i,), group == i, group != i
    else:
        mask = np.ones_like(ds.y, dtype=bool)
        yield (), mask, mask


def score(ds, families, z, values, mode, transferred):
    """Fit beta or (beta, gamma) on disjoint comparisons, predict held logits once."""
    diff = values[:, ds.ib] - values[:, ds.ia]
    dz = z[ds.ib] - z[ds.ia]
    logits = {k: np.full_like(diff, np.nan) for k in ("plain", "head", "transfer")}
    params = []
    for key, held, train in blocks(ds, families, mode):
        y, w = ds.y[train], ds.weight[train]
        if np.isfinite(logits["plain"][:, held]).any():
            raise ValueError("Revisited a held comparison")
        rows = []
        for seed, x in enumerate(diff):
            b0, b, gamma = fit(x[train], dz[train], y, w)
            alpha = transferred[seed]
            bt = cv.calibrate(x[train] + alpha*dz[train], y, w)
            rows.append(dict(beta0=float(b0), beta=float(b), gamma=float(gamma), alpha=float(gamma/b),
                             transfer_alpha=alpha, transfer_beta=float(bt)))
            logits["plain"][seed, held] = b0 * x[held]
            logits["head"][seed, held] = b*x[held] + gamma*dz[held]
            logits["transfer"][seed, held] = bt*(x[held] + alpha*dz[held])
        params.append(dict(block=key, fit_pairs=int(train.sum()), held_pairs=int(held.sum()), seeds=rows))
    if not all(np.isfinite(v).all() for v in logits.values()):
        raise ValueError("Missing cross-fitted scores")
    loss = {k: np.logaddexp(0., t) - ds.y*t for k, t in logits.items()}
    acc = {k: .5 + .5*np.sign(t)*(2*ds.y-1) for k, t in logits.items()}
    return loss, acc, params


def describe(ds, families, z, values, mode, transferred, masks):
    losses, acc, params = score(ds, families, z, values, mode, transferred)
    out = dict(params=params, metrics={}, comparisons={})
    for k in losses:
        out["metrics"][k] = {key: float(np.average(vals.mean(0), weights=ds.weight))
                             for key, vals in (("nll", losses[k]), ("accuracy", acc[k]))}
        if k == "plain":
            continue
        delta = losses[k] - losses["plain"]
        summary = base.paired_contrast(ds, delta, masks["both_short"])
        summary["groups"] = {n: float(np.average(delta.mean(0)[m], weights=ds.weight[m]))
                             for n, m in masks.items()}
        summary["leave_one_mapset_out"] = base.family_sensitivity(ds, delta.mean(0), families)
        out["comparisons"][k] = summary
    return out


def load_scores(val, arm):
    data, metadata = [], []
    for seed in base.SEEDS:
        if arm in ("S", "zero_od"):
            folder = ROOT / str(seed) / "S" / "warm" if arm == "S" else ROOT / "od_control" / str(seed)
            row = rf.load_row(folder, seed, "S", "warm")
            if (arm == "zero_od") != (row.get("od_input") == "zero"):
                raise ValueError("Unexpected OD routing")
        else:
            folder = rf.old.OUTPUT / "p2" / str(seed) / arm
            row = json.loads((folder / "result.json").read_text())
            if (row["seed"] != seed or row["arm"] != arm or row["schedule_sha256"] != rf.PREFIX_DIGESTS[seed]
                    or row["od_slope"] != 0 or row["budget"] != 100000 or row["scale"] != .4
                    or row["power"] != 2 or row["checkpoint_sha256"] != base.digest(folder / "final.pt")
                    or row["val_scores_sha256"] != base.digest(folder / "val_scores.csv")):
                raise ValueError(folder)
        table = pd.read_csv(folder / "val_scores.csv", float_precision="round_trip").set_index(
            "beatmap_id", verify_integrity=True)
        data.append(val.vector(table.score.to_dict()))
        metadata.append(row)
    return np.stack(data), metadata


def repeat_mapsets(ds, families, z, values, transferred):
    """Five fixed partitions. Each uses the same endpoint exclusion on all 15 blocks."""
    ids, codes = np.unique(families, return_inverse=True)
    result = []
    for i in range(5):
        # Relabel sets, preserving membership, before the existing fixed fold permutation.
        assignment = families if i == 0 else np.random.default_rng(SEED+i).permutation(len(ids))[codes]
        loss, _, _ = score(ds, assignment, z, values, "mapset", transferred)
        result.append({key: float(np.average((loss[key] - loss["plain"]).mean(0), weights=ds.weight))
                       for key in ("head", "transfer")})
    return result


def trained_readout(ds, families, scores):
    """Cross-fit just the BT scale, keeping all three trained scores unchanged."""
    logits = {k: np.full((len(base.SEEDS), len(ds.y)), np.nan) for k in scores}
    for _, held, train in blocks(ds, families, "mapset"):
        for k, points in scores.items():
            for seed, point in enumerate(points):
                x = point[ds.ib] - point[ds.ia]
                b = cv.calibrate(x[train], ds.y[train], ds.weight[train])
                logits[k][seed, held] = b*x[held]
    if not all(np.isfinite(v).all() for v in logits.values()):
        raise ValueError("Incomplete held predictions")
    losses = {k: np.logaddexp(0., t) - ds.y*t for k, t in logits.items()}
    means = {k: float(np.average(x.mean(0), weights=ds.weight)) for k, x in losses.items()}
    contrasts = {}
    for k in ("S", "zero_od"):
        row = base.paired_contrast(ds, losses["head"] - losses[k], np.zeros_like(ds.y, dtype=bool))
        contrasts["head-"+k] = {f: row[f] for f in ("by_seed", "mean", "ci_95")}
    return dict(means=means, contrasts=contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-control", action="store_true")
    parser.add_argument("--repeat-mapsets", action="store_true",
                        help="Recheck the primary target across five mapset partitions")
    parser.add_argument("--trained-head", action="store_true", help="Check only beta calibration on matched arms")
    args = parser.parse_args()
    val = base.validation_set(base.development_rows())
    datasets = dict(dan=rf.target_set(val, .965), validation=val)
    features = cv.FEATURES
    if base.digest(features) != cv.FEATURES_SHA256 or base.digest(rf.old.OD_TABLE) != rf.old.OD_DIGEST:
        raise ValueError("OD / feature digest mismatch")
    feat = pd.read_csv(features).set_index("beatmap_id", verify_integrity=True)
    lengths = feat.loc[val.ids, "n_frames"].to_numpy()
    nps, families = base.validation_features(val, lengths, features)
    if args.trained_head:
        from scripts import cnn_rf_od_head as head
        scores = {a: load_scores(val, a)[0] for a in ("S", "zero_od")}
        points = []
        for seed in base.SEEDS:
            ref = json.loads((ROOT / str(seed) / "S/warm/config.json").read_text())
            folder = head.OUTPUT / str(seed)
            head.check_head(folder, ref)
            table = pd.read_csv(folder / "val_scores.csv", float_precision="round_trip")
            points.append(val.vector(table.set_index("beatmap_id", verify_integrity=True).score.to_dict()))
        scores["head"] = np.stack(points)
        report = {k: trained_readout(ds, families, scores) for k, ds in datasets.items()}
        base.dump(ROOT / "od_head/beta_by_mapset.json", dict(split="val", fold_seed=SEED, readouts=report))
        print(report)
        return
    od_table = pd.read_csv(rf.old.OD_TABLE, float_precision="round_trip").set_index("beatmap_id")
    raw = od_table.loc[val.ids, "od"].to_numpy()
    tag = "od_probe_control" if args.with_control else "od_probe"
    arms = ARMS + (("zero_od",) if args.with_control else ())
    scores, hashes, scaler = {}, {}, None
    digest = base.digest(base.data.SPLIT)
    for arm in arms:
        scores[arm], meta = load_scores(val, arm)
        scaler = scaler or meta[0]["scaler"]
        if any(row["scaler"] != scaler or row["split_sha256"] != digest
               or row["od_sha256"] != rf.old.OD_DIGEST for row in meta):
            raise ValueError(arm)
        hashes[arm] = [r["val_scores_sha256"] for r in meta]
    z = ((raw - scaler["mean"]) / scaler["std"]).astype(np.float32).astype(float)
    transferred = [json.loads((rf.old.OUTPUT / "p2" / str(s) / "od_head" / "result.json").read_text())["od_slope"]
                   for s in base.SEEDS]
    if args.repeat_mapsets:
        rows = {a: repeat_mapsets(datasets["dan"], families, z, values, transferred)
                for a, values in scores.items() if a in ("S", "no_tempo", "zero_od")}
        print(rows)
        base.dump(ROOT / (tag + "_partitions.json"), dict(target=.965, seed=SEED, deltas=rows))
        return
    report = dict(split="val", fold_seed=SEED, scores=hashes, scaler=scaler, readouts={},
                  notes=["Head is beta*score + gamma*z, alpha=gamma/beta. Transfer uses old OD-head slopes.",
                         "In-sample is optimistic. Account intervals condition on fitted scales and weights."])
    for name, ds in datasets.items():
        outputs = report["readouts"][name] = {}
        excluded = np.isin(families, PRIOR_SETS)
        masks = {**base.group_masks(ds, lengths, nps), **rf.masks_for_od(ds, rf.old.OD_TABLE),
                 "without_two": ~(excluded[ds.ia] | excluded[ds.ib]),
                 "od_gap_ge_1": np.abs(raw[ds.ia] - raw[ds.ib]) >= 1.}
        for arm in arms:
            outputs[arm] = {}
            for mode in MODES:
                rec = describe(ds, families, z, scores[arm], mode, transferred, masks)
                outputs[arm][mode] = rec
                c = rec["comparisons"]
                print(name, arm, mode, round(rec["metrics"]["plain"]["nll"], 6),
                      [round(c[k]["mean"], 6) for k in ("head", "transfer")], flush=True)
    base.dump(ROOT / (tag + ".json"), report)


if __name__ == "__main__":
    main()
