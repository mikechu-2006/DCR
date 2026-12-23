"""Seed-0 continuations of V, calibrated exclusively on the uncapped validation set.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -Bu scripts/cnn_sv35_nocap_budget_eval.py --arms N L F P

O and V are always included. A suffix d disables u before calibration. The
frozen O ensemble defines bins only. Each contrast is later minus earlier in
the supplied order, with native readouts following their d-only controls.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_nocap as p4  # noqa: E402
from scripts import cnn_sv35_nocap_eval as ev, cnn_sv35_nocap_val as cv  # noqa: E402

ha = ev.ha
sha, read = ha.ext.sha, ha.ext.read
METRICS = ("sat", "bt", "acc")
MODES = {"full": False, "dan": True}


def arm_names(extra):
    names = ["O", "V", *extra]
    keys = names + [name+"d" for name in names[1:]]
    if len(set(keys)) != len(keys) or any(not re.fullmatch("[A-Za-z][A-Za-z0-9]*", a) for a in extra):
        raise ValueError(f"Invalid or ambiguous arm names: {extra}")
    return names


def budget_endpoint(folder, arm, parent):
    path = folder.parents[1] / "plans/budget.json"
    meta = read(path)
    ha.ext.require(meta, path, seed=0, protocol=p4.PROTOCOL, parent=parent)
    plan = meta["plans"][arm]
    if sha(path.with_name(arm+".npz")) != plan["sha256"]:
        raise ValueError(f"Changed training plan for {arm}")
    prefix = meta["prefix"]["drawn"]
    return dict(budget_arm=arm, stage="budget", parent=parent, parent_state=meta["parent_state"],
                initial=meta["parent_state"], budget_manifest=sha(path), schedule=meta["prefix_digest"],
                offset=meta["start"], steps=plan["steps"], plan=plan["digest"],
                total_views=prefix+plan["drawn"], retained=prefix+plan["retained"])


def read_v(folder, ds, frames, arm, parent):
    """Check ancestry and restrict score reads to the requested split."""
    meta = read(folder / "result.json")
    endpoint = dict(target=50, stage="extension") if arm == "V" else budget_endpoint(folder, arm, parent)
    ha.ext.require(meta["config"], folder, protocol=p4.PROTOCOL, manifest=sha(p4.SPLIT_INFO),
                   seed=0, variant="V", arm="H60", objective="heteroscedastic_bounded",
                   ridge=ha.PENALTY, power=2, scale=.4, sv=False, od_input="head",
                   random_mirror=True, jitter=True, mirror_prob=.5, phase_ms=20, **endpoint)
    f = folder / f"{ds.split}_scores.csv"
    hashes = {name: sha(folder / name) for name in ("final.pt", "train_scores.csv", f.name)}
    if not hashes.items() <= meta["files"].items():
        raise ValueError(f"Endpoint hash mismatch at {folder}")
    rows = pd.read_csv(f, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    np.testing.assert_array_equal(sorted(rows.index), ds.ids)
    rows = rows.loc[ds.ids]
    np.testing.assert_array_equal(rows.n_frames, [frames[i] for i in ds.ids])
    if "split" in rows and not rows.split.eq(ds.split).all():
        raise ValueError(f"Invalid split at {f}")
    output = rows[["score", "u"]].to_numpy(float).T
    if not np.isfinite(output).all() or np.any(np.abs(output[1]) > .700001):
        raise ValueError(f"Invalid predictions at {f}")
    return output, dict(model=hashes["final.pt"], scores=hashes[f.name], metadata=sha(folder / "result.json"),
                        endpoint=endpoint)


def load(ds, frames, arms, root):
    old, hashes = ha.load(ds, frames)
    files = {"O": hashes}
    scores = {"O": np.stack((old["0"], np.zeros_like(old["0"])))}
    for arm in arms[1:]:
        folder = (root if arm == "V" else root/"budget") / arm / "0"
        parent = None if arm == "V" else files["V"]["model"]
        out, files[arm] = read_v(folder, ds, frames, arm, parent)
        scores[arm+"d"] = np.stack((out[0], np.zeros_like(out[0])))
        scores[arm] = out
    return scores, files, old["ensemble"]


def masks(ds, baseline, dan):
    """Recover row identities, then check pair order including 96.5% filtering."""
    rows = ds.rows
    blocks = [idx[np.array(np.triu_indices(len(idx), 1))] for idx in
              rows.groupby("player_id", sort=False).indices.values() if len(idx) > 1]
    a, b = np.concatenate(blocks, axis=1)
    loss = rows.loss.to_numpy(float)
    if dan:
        passed = loss <= np.log1p(-.965)
        keep = passed[a] != passed[b]
        a, b = a[keep], b[keep]
    ids = rows.beatmap_id.map(ds.pos).to_numpy()
    np.testing.assert_array_equal(ids[a], ds.ia)
    np.testing.assert_array_equal(ids[b], ds.ib)
    np.testing.assert_array_equal(.5 + .5*np.sign(loss[b]-loss[a]), ds.y)
    high = loss < np.log1p(-.995)
    old, one, two = ~(high[a] | high[b]), high[a] ^ high[b], high[a] & high[b]
    gap = np.abs(baseline[ds.ib]-baseline[ds.ia])
    groups = dict(all=np.ones(len(gap), bool), old=old, one_high=one, two_high=two,
                  lt1=gap < 1, lt3=gap < 3, ge3=gap >= 3, ge6=gap >= 6,
                  old_near=old & (gap < 1), old_ge6=old & (gap >= 6),
                  one_high_near=one & (gap < 1), two_high_near=two & (gap < 1))
    return {name: use for name, use in groups.items() if use.any()}


def fit(ds, diff, idx):
    if ds.split != "val":
        raise ValueError("Calibration requires validation data")
    d, y, w = diff[idx], ds.y[idx], ds.weight[idx]
    beta = float(ha.du.fit_slope(d, y, w))
    return dict(beta=beta, **ev.saturated(beta*d, y, w, ha.PENALTY))


def losses(diff, y, params):
    logits = ha.predict(diff, params)
    fields = {k: np.logaddexp(0., z)-y*z for k, z in logits.items()}
    fields["acc"] = ((1+np.sign(diff))/2 == y).astype(float)
    return fields


def validate(ds, family, scores):
    folds = cv.family_folds(ds, family)
    values, parameters, split_params = {}, {}, {}
    for arm, output in scores.items():
        diff = ev.oriented(ds, output)
        parameters[arm] = fit(ds, diff, slice(None))
        part = split_params[arm] = {}
        fields = {k: np.full(len(ds.y), np.nan) for k in METRICS}
        for name, train, held in folds:
            if not len(held):
                continue
            part[name] = fit(ds, diff, train)
            for k, v in losses(diff[held], ds.y[held], part[name]).items():
                fields[k][held] = v
        for k, v in fields.items():
            if not np.isfinite(v).all():
                raise ValueError(f"Invalid out-of-fold predictions for {arm}.{k}")
            values[f"{arm}.{k}"] = v
    return values, parameters, split_params


def heldout(ds, scores, files, frozen):
    """Test using the exact endpoints and full-validation parameters pinned on disk."""
    if ds.split != "test" or set(scores) != set(frozen["parameters"]):
        raise ValueError("Test arms differ from calibration")
    for arm, source in files.items():
        prev = frozen["files"][arm]
        if arm == "O":
            if any(source[s]["model"] != prev[s]["model"] for s in ev.SEEDS):
                raise ValueError("Changed O ensemble")
        elif (source["model"], source["metadata"]) != (prev["model"], prev["metadata"]):
            raise ValueError(f"Changed endpoint for {arm}")
    values = {}
    for arm, output in scores.items():
        fields = losses(ev.oriented(ds, output), ds.y, frozen["parameters"][arm])
        values.update({f"{arm}.{k}": v for k, v in fields.items()})
    return values


def summarize(ds, family, groups, values, draws):
    names = list(dict.fromkeys(key.split(".")[0] for key in values))
    pairs = [(f"{b}.{k}", f"{a}.{k}") for a, b in combinations(names, 2) for k in METRICS]
    pairs.extend((f"{a}.sat", f"{a}.bt") for a in names)
    out, seen = {}, {}
    for name, use in groups.items():
        key = np.packbits(use).tobytes()
        if key not in seen:
            seen[key] = ev.paired(ds, family, use, values, pairs, draws)
        out[name] = seen[key]
    return out


def reproduce(groups, reference):
    """Check the seed-0 baseline after scoring, without using it for calibration."""
    obs = groups["all"]["metrics"]
    errors = [abs(obs[f"{arm}.{key}"]-reference[arm]["0"][key])
              for arm in ("O", "V", "Vd") for key in METRICS]
    if max(errors) > 2e-11:
        raise ValueError(f"Baseline mismatch {max(errors)}")
    return max(errors)


def run(extra, root=ev.ROOT):
    arms = arm_names(extra)
    out = root / "budget" / "eval" / "_".join(arms)
    out.mkdir(exist_ok=True, parents=True)
    frames = p4.ChartCache().frames
    families = p4.chart_table().beatmapset_id
    draws = ha.study.DRAWS
    sources = {"new": p4, "old": p4.capped}
    fit_report = dict(arms=arms, seed=0, draws=draws, cap=ha.CAP, ridge=ha.PENALTY,
                      protocols={k: api.PROTOCOL for k, api in sources.items()},
                      manifests={k: sha(api.SPLIT_INFO) for k, api in sources.items()},
                      code={p.name: sha(p) for p in map(Path, (__file__, ev.__file__, cv.__file__, ha.__file__))},
                      gap_reference="O ensemble raw d", fold_seed=cv.cv.SEED, modes={})
    for mode, dan in MODES.items():
        ds = p4.evaluation("val", dan=dan)
        family = families.loc[ds.ids].to_numpy()
        scores, files, baseline = load(ds, frames, arms, root)
        values, params, folds = validate(ds, family, scores)
        groups = summarize(ds, family, masks(ds, baseline, dan), values, draws)
        fit_report["modes"][mode] = dict(files=files, coverage=ds.coverage, parameters=params,
                                         folds=folds, groups=groups)
        print("Validation OOF", mode, groups["all"]["metrics"], flush=True)
        del values
    oof = root / "val_oof.json"
    if oof.is_file():
        previous = {arm: {"0": model["0"]["all"]} for arm, model in read(oof)["models"].items()}
        fit_report["reproduction"] = dict(sha256=sha(oof), max_absolute_error=reproduce(
            fit_report["modes"]["full"]["groups"], previous))
    pinned = out / "val_fit.json"
    ev.write(pinned, fit_report)
    frozen = read(pinned)
    report = dict(arms=arms, seed=0, draws=draws, val_sha256=sha(pinned), tests={})
    for target, api in sources.items():
        results = report["tests"][target] = {}
        for mode, dan in MODES.items():
            ds = api.evaluation("test", dan=dan)
            family = families.loc[ds.ids].to_numpy()
            scores, files, baseline = load(ds, frames, arms, root)
            values = heldout(ds, scores, files, frozen["modes"][mode])
            groups = summarize(ds, family, masks(ds, baseline, dan), values, draws)
            results[mode] = dict(coverage=ds.coverage, files=files, groups=groups)
            print("Test", target, mode, groups["all"]["metrics"], flush=True)
            del values
    reference = root / "eval/OABCURV/heldout.json"
    if reference.is_file():
        previous = read(reference)["tests"]
        report["reproduction"] = dict(sha256=sha(reference), max_absolute_error=max(
            reproduce(report["tests"][target][mode]["groups"],
                      previous[target][mode]["calibrated"]["new"]["by_seed"])
            for target in sources for mode in MODES))
    ev.write(out / "heldout.json", report)
    print(out, flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=[], help="Additional budget arms, e.g. N L F P")
    run(parser.parse_args().arms)
