"""Check frozen OD experiments, calibration by held mapsets and fixed-parameter reweighting."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_od_local_train as run, cnn_od_local_summary as report  # noqa: E402
from scripts import cnn_rf_od_interaction as compare, cnn_input_threshold_cv as cv  # noqa: E402

base = report.base


def cv_losses(ds, families, points):
    result = np.full((len(points), len(ds.y)), np.nan)
    differences = points[:, ds.ib] - points[:, ds.ia]
    for _, held, train in cv.blocks(ds, families):
        for k, x in enumerate(differences):
            beta = cv.calibrate(x[train], ds.y[train], ds.weight[train])
            t = beta * x[held]
            result[k, held] = np.logaddexp(0., t) - ds.y[held]*t
    if not np.isfinite(result).all():
        raise ValueError("Missing cross-fitted losses")
    return result


def main():
    summary = json.loads((run.OUTPUT/"summary.json").read_text())
    val = base.validation_set(base.development_rows())
    sets = dict(dan=run.rf.target_set(val, .965), validation=val)
    scaler = summary["common"]["scaler"]
    ods = pd.read_csv(run.rf.old.OD_TABLE, float_precision="round_trip").set_index("beatmap_id")
    z = ((ods.od - scaler["mean"])/scaler["std"])
    cuts = [-np.inf, -1, 0, 1, np.inf]
    counts = {k: np.histogram(z[ods.split == k], bins=cuts)[0].tolist() for k in ("train", "val")}
    vec = z.loc[val.ids].to_numpy(np.float32)
    slopes, tables, schedule = {}, {}, {}
    rows = base.development_rows(with_train=True)
    for seed in base.SEEDS:
        plan, views = run.continuation(run.rf.data.sample_plan(rows, seed), seed)
        schedule[seed] = dict(steps=len(plan), views=views)
        settings = {**schedule[seed], "schedule_sha256": run.train.plan_digest(plan),
                    "train_sha256": base.digest(run.__file__), "model_sha256": base.digest(run.heads.__file__)}
        reference = None
        for a in run.ARMS:
            folder = run.OUTPUT / str(seed) / a
            cfg = json.loads((folder/"config.json").read_text())
            if any(cfg.get(k) != v for k, v in settings.items()):
                raise ValueError(f"Plan or code mismatch at {folder}")
            state, meta = run.rf.load_checkpoint(folder, cfg)
            model = run.heads.SensitivityHead(a, meta["source_alpha"])
            model.load_state_dict(state)
            if (model.alpha < 0).any() or meta["slopes"] != model.alpha.detach().flatten().tolist():
                raise ValueError("Invalid saved slopes")
            data = pd.read_csv(folder/"val_scores.csv", float_precision="round_trip",
                               index_col="beatmap_id").loc[val.ids]
            if reference is None:
                reference = data.d0.to_numpy()
            np.testing.assert_allclose(data.d0, reference, rtol=0, atol=1.e-6)
            if a in ("A", "D"):
                term = (vec * meta["alpha"] if a == "A" else
                        model._piecewise(torch.from_numpy(vec))[0].detach().numpy())
                np.testing.assert_allclose(data.score, reference+term, rtol=0, atol=2.e-6)
            if a not in ("C", "E") and (np.max(np.abs(data.changed_score)) >= 2e-6 or data.tv.max() != 0.):
                raise ValueError("Unexpected reweighting in a fixed-weight arm")
            if (not np.isfinite(data.to_numpy()).all() or data.slope.min() < -1e-6
                    or data.tv.max() > 1.0001 or data.changed_score.min() < -2e-5):
                raise ValueError("Invalid slope or aggregation change")
            slopes.setdefault(a, []).append(meta["slopes"])
            tables.setdefault(a, []).append(data)
    _, families = base.validation_features(val, tables["A"][0].n_frames.to_numpy(), cv.FEATURES)
    diag = {}
    for a, dfs in tables.items():
        diag[a] = dict(slope_mean_by_interval=np.mean(slopes[a], 0).tolist(), slopes=slopes[a])
        if a == "B":
            diag[a]["slope_per_seed"] = [dict(mean=float(d.slope.mean()), std=float(d.slope.std(ddof=0)),
                                             quantiles=d.slope.quantile([.1, .5, .9]).tolist()) for d in dfs]
        for k in ("tv", "changed_score", "slope"):
            values = np.stack([d[k].to_numpy() for d in dfs])
            diag[a][k] = dict(mean=float(values.mean()), quantiles=np.quantile(values, [.1, .5, .9, .99]).tolist())
    results = {}
    for key, ds in sets.items():
        original = summary["readouts"][key]["by_seed"]
        weight = ds.weight
        losses, fixed, reweighting = {}, {}, {}
        for a, dfs in tables.items():
            score = np.stack([df.score.to_numpy() for df in dfs])
            losses[a] = cv_losses(ds, families, score)
            fixed[a] = np.stack([ds.losses(v, ref["beta"]) for v, ref in zip(score, original["A"], strict=True)])
            if a in ("C", "E"):
                reweighting[a] = np.stack([
                    ds.losses(df.score.to_numpy(), row["beta"])
                    - ds.losses((df.score-df.changed_score).to_numpy(), row["beta"])
                    for df, row in zip(dfs, original[a], strict=True)])
        all_pairs = np.ones(len(ds.y), bool)
        pairs = [(a,b) for a,b in report.PAIRS if b in tables]
        diffs = {a+"-"+b: losses[a]-losses[b] for a,b in pairs}
        raw = {a+"-"+b: fixed[a]-fixed[b] for a,b in pairs}
        middle = np.abs(vec) <= 1.
        both = middle[ds.ia] & middle[ds.ib]
        # Change only the B slope. No labels are used to average the chart responses.
        varying, shared, control = [], [], []
        for b, a, row in zip(tables["B"], tables["A"], original["B"], strict=True):
            beta = row["beta"]
            np.testing.assert_allclose(b.score, b.d0 + vec*b.slope, atol=2e-6, rtol=0)
            varying.append(ds.losses(b.score.to_numpy(), beta))
            shared.append(ds.losses(b.d0.to_numpy() + vec*b.slope.mean(), beta))
            control.append(ds.losses(a.score.to_numpy(), beta))
        components = {"B-constant_B": np.subtract(varying, shared), "constant_B-A": np.subtract(shared, control)}
        results[key] = dict(mapset_cv={a: float(np.average(v.mean(0), weights=weight)) for a,v in losses.items()},
                            slope_components=compare.measure(ds, components, all_pairs),
                            paired_cv=compare.measure(ds, diffs, all_pairs),
                            fixed_beta=compare.measure(ds, raw, all_pairs),
                            middle=compare.measure(ds, raw, both), tail=compare.measure(ds, raw, ~both),
                            reweighting=compare.measure(ds, reweighting, all_pairs))
        print(key, results[key]["mapset_cv"], flush=True)
    base.dump(run.OUTPUT/"diagnostics.json", dict(split="val", schedule=schedule, counts=counts, arms=diag,
              readouts=results, notes=["CV excludes the mapset folds on both endpoints when fitting beta.",
                  "constant_B uses each seed's average B slope over unlabeled validation charts and fixed B beta.",
                  "Middle: both charts have abs(z)<=1. Tail: at least one outside. Both use A beta.",
                  "Reweighting: learned local score minus the same trained head with fixed original pool weights.",
                  "tv: total variation between the base and adjusted pool derivative weights."]))


if __name__ == "__main__":
    main()
