"""Out-of-fold full validation for the uncapped P4/SV35 experiment.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -Bu scripts/cnn_sv35_nocap_val.py

No test scores or outcomes are needed. Each calibration excludes both chart-family
folds represented by the held-out pair. Only complete three-seed groups enter.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_calibration as cv
from scripts import cnn_sv35_ha50_mixture as mix
from scripts import cnn_sv35_nocap_eval as links

study = cv.study
SEEDS = links.SEEDS
GROUPS = ("all", "lt1", "lt3", "ge3", "ge6")


def complete_arms(root):
    missing = {arm: [s for s in SEEDS if not all((root / arm / s / name).is_file()
                                               for name in ("val_scores.csv", "result.json"))]
               for arm in links.ARMS[1:]}
    return ["O", *(arm for arm, seeds in missing.items() if not seeds)], missing


def family_folds(ds, family):
    """Validate the pair partition and exclusion of either held-out family fold."""
    if ds.split != "val":
        raise ValueError("Expected validation comparisons only")
    folds = list(cv.make_folds(ds, family, "family", cv.SEED))
    assigned = cv.assign_folds(family, cv.SEED)
    a, b = assigned[ds.ia], assigned[ds.ib]
    for _, train, held in folds:
        if not len(held):
            continue
        touched = np.unique(np.r_[a[held], b[held]])
        if not len(train) or np.isin(a[train], touched).any() or np.isin(b[train], touched).any():
            raise ValueError("Calibration set must omit both held folds")
    np.testing.assert_array_equal(np.sort(np.concatenate([ev for _, _, ev in folds])),
                                  np.arange(len(ds.y)))
    return folds


def crossfit(ds, folds, output, *, mixture):
    if ds.split != "val":
        raise ValueError("Validation only")
    d = output[0]
    diff = links.oriented(ds, output)
    reverse = np.where(diff >= 0, 1.-ds.y, ds.y)
    labels = [*links.METRICS] + (["mix"] if mixture else [])
    metrics = {k: np.full(len(diff), np.nan) for k in labels}
    params = {}
    for name, train, held in folds:
        if not len(held):
            continue
        if np.isfinite(metrics["bt"][held]).any():
            raise ValueError("Overlapping held sets")
        model = links.fit_links(diff[train], ds.y[train], ds.weight[train])
        values = links.losses(diff[held], ds.y[held], model)
        if mixture:
            gap = model["beta"] * np.abs(diff)
            theta = mix.fit("mix", gap[train], reverse[train], ds.weight[train])
            p, _ = mix.reverse("mix", gap[held], theta)
            values["mix"] = mix.nll(p, reverse[held])
            model["mix"] = dict(zip(mix.SPEC["mix"]["keys"], theta.tolist(), strict=True))
        for k in labels:
            metrics[k][held] = values[k]
        params[name] = model
    if not all(np.isfinite(v).all() for v in metrics.values()):
        raise ValueError("Missing or nonfinite out-of-fold predictions")
    np.testing.assert_array_equal(metrics["acc"], (1+np.sign(d[ds.ib]-d[ds.ia]))/2 == ds.y)
    return metrics, params


def group_masks(ds, baseline, frames):
    """Bins are fixed before comparing models, using the frozen old ensemble."""
    gap = np.abs(baseline[ds.ib] - baseline[ds.ia])
    duration = study.duration_masks(ds, frames)
    masks = dict(all=duration["all"], lt1=gap < 1., lt3=gap < 3., ge3=gap >= 3., ge6=gap >= 6.)
    masks.update({k: duration[k] for k in study.CELLS})
    return {k: v for k, v in masks.items() if v.any()}


def reliability(ds, folds, params, output, baseline):
    """Held-out ensemble error probabilities, on the same old-score bins as the tests."""
    diff = links.oriented(ds, output)
    old_gap = np.abs(baseline[ds.ib] - baseline[ds.ia])
    fields = {"observed": .5-np.sign(diff)*(ds.y-.5)}
    fields.update({k: np.full(len(diff), np.nan) for k in (*links.LINKS, "mix")})
    for key, _, ev in folds:
        if not len(ev):
            continue
        model = params[key]
        for name, z in links.predict(diff[ev], model).items():
            fields[name][ev] = expit(-np.abs(z))
        theta = [model["mix"][k] for k in mix.SPEC["mix"]["keys"]]
        fields["mix"][ev], _ = mix.reverse("mix", model["beta"]*np.abs(diff[ev]), theta)
    edges = ((0, 1), (1, 3), (3, 6), (6, 9), (9, None), (6, None))
    bins = {(f"{lo}-{hi}" if hi else f"{lo}+"): (old_gap >= lo) & (old_gap < (hi or np.inf))
            for lo, hi in edges}
    return averages(ds, {g: use for g, use in bins.items() if use.any()}, fields)


def averages(ds, masks, fields):
    return {g: {k: float(np.average(v[use], weights=ds.weight[use])) for k, v in fields.items()}
            for g, use in masks.items()}


def evaluate_arm(ds, folds, masks, members):
    if set(members) != {*SEEDS, "ensemble"}:
        raise ValueError("Three matched seeds and their ensemble required")
    np.testing.assert_allclose(members["ensemble"], np.mean([members[s] for s in SEEDS], axis=0),
                               atol=1e-12, rtol=0)
    mean, summary, fits = {}, {}, {}
    for s in SEEDS:
        scores, fits[s] = crossfit(ds, folds, members[s], mixture=False)
        summary[s] = averages(ds, masks, scores)
        for k, v in scores.items():
            if k not in mean:
                mean[k] = np.zeros_like(v)
            mean[k] += v/len(SEEDS)
    ensemble, fits["ensemble"] = crossfit(ds, folds, members["ensemble"], mixture=True)
    summary["single"] = averages(ds, masks, mean)
    summary["ensemble"] = averages(ds, masks, ensemble)
    return dict(single=mean, ensemble=ensemble), summary, fits


def paired(ds, family, masks, arms, mode):
    """Compare links within each arm and the same metrics across paired arms."""
    fields, pairs = {}, links.contrasts(list(arms))
    for arm, results in arms.items():
        row = results[mode]
        fields.update({f"{arm}.{k}": v for k, v in row.items()})
        if "mix" in row:
            pairs.extend((f"{arm}.mix", f"{arm}.{k}") for k in links.LINKS)
    if mode == "ensemble":
        pairs += [(a.replace(".bt", ".mix"), b.replace(".bt", ".mix"))
                  for a, b in pairs if a.endswith(".bt") and b.endswith(".bt")]
    return {group: links.paired(ds, family, masks[group], fields, pairs, study.DRAWS)["contrasts"]
            for group in GROUPS if group in masks}


def main():
    from dcr import cnn_p4_nocap as p4

    ds = p4.evaluation("val")
    cache = p4.ChartCache()
    arms, missing = complete_arms(p4.RUN_DIR)
    scores, hashes = links.load_scores(ds, cache.frames, arms, root=p4.RUN_DIR)
    family = p4.chart_table().loc[ds.ids, "beatmapset_id"].to_numpy()
    frames = np.array([cache.frames[i] for i in ds.ids])
    folds = family_folds(ds, family)
    masks = group_masks(ds, scores["O"]["ensemble"][0], frames)
    metrics, summaries, fits, errors = {}, {}, {}, {}
    for name, members in scores.items():
        metrics[name], summaries[name], fits[name] = evaluate_arm(ds, folds, masks, members)
        errors[name] = reliability(ds, folds, fits[name]["ensemble"], members["ensemble"], scores["O"]["ensemble"][0])
        for mode in ("single", "ensemble"):
            print(name, mode, summaries[name][mode]["all"], flush=True)
    contrasts = {mode: paired(ds, family, masks, metrics, mode) for mode in ("single", "ensemble")}
    groups = {k: dict(pairs=int(m.sum()), share=float(ds.weight[m].sum()/ds.weight.sum())) for k, m in masks.items()}
    source = [Path(__file__), Path(links.__file__), Path(mix.__file__), Path(cv.__file__)]
    result = dict(protocol=p4.PROTOCOL, split="val", weights="record", pairs=len(ds.y), draws=study.DRAWS,
                  coverage=ds.coverage, ties=int((ds.y == .5).sum()), manifest=cv._sha(p4.SPLIT_INFO),
                  code={p.name: cv._sha(p) for p in source}, sat_penalty=links.ha.PENALTY,
                  sat0_penalty=0., cap=links.ha.CAP, mixture_penalty=mix.RIDGE, spec=mix.SPEC,
                  gap_anchor="O.ensemble", groups=groups, seed=cv.SEED, folds=cv.N_FOLDS,
                  partitions={k: [len(train), len(ev)] for k, train, ev in folds},
                  hashes=hashes, missing=missing, models=summaries, parameters=fits, paired=contrasts,
                  reliability=errors)
    path = p4.RUN_DIR / "val_oof.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    links.write(path, result)
    print(path, "missing seeds", missing)


if __name__ == "__main__":
    main()
