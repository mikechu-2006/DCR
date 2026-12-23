"""Compare frozen H60 models on A995, with calibration on A995 validation only."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_nocap_budget_eval as budget  # noqa: E402
from scripts import cnn_sv35_nocap_budget_plan as plan  # noqa: E402

ev, p4 = budget.ev, budget.p4.capped
OUT = ev.ROOT / "budget" / "old_target"
CONTRASTS = (
    ("A3", "O3"), ("V3", "O3"), ("plain3", "O3"),
    ("N", "V"), ("L", "N"), ("L", "O"), ("L", "O3"), ("F", "N"), ("F", "P"),
    ("L", "Ld"), ("Ld", "Nd"), ("Ologit", "O3"),
)


def easy_mass():
    """Count pairs in each training period analytically. No regrouping after masking."""
    scores, files = plan.reference()
    rows = p4.load_records("train")
    passed = rows.loss.to_numpy(float) <= plan.PASS
    easy = plan.easy_flags(rows, scores)
    grouped = rows.assign(passed=passed, easy=easy, both=easy & passed).groupby("player_id")
    n = grouped.size().to_numpy()
    w = 2. / np.maximum(n-1, 1)
    p, e, b = grouped[["passed", "easy", "both"]].sum().to_numpy(dtype=np.int64).T
    result = dict(reference=files, margin=plan.MARGIN)
    for mode, total, removed in (("full", n*(n-1)//2, e*(e-1)//2), ("dan", p*(n-p), b*(e-b))):
        key = "pairs" if mode == "full" else "dan_pairs"
        if total.sum() != p4.manifest()["coverage"]["train"][key]:
            raise ValueError("Training pair counts differ from the pinned protocol")
        result[mode] = dict(total=int(total.sum()), removed=int(removed.sum()),
                            weight_share=float((w @ removed) / (w @ total)))
    result["both_passed_share_of_removed"] = float((w @ (b*(b-1))) / (w @ (e*(e-1))))
    return result


def plain(ds, frames):
    """Unaugmented 500k controls from the matched continuation study."""
    files, scores = {}, []
    for seed in ev.SEEDS:
        folder = p4.RUN_DIR / "seedmerge/continue" / f"solo{seed}"
        result = budget.read(folder / "result.json")
        budget.ha.ext.require(result["config"], folder, arm="solo", seed=int(seed), protocol=p4.PROTOCOL)
        model = budget.sha(folder / "final.pt")
        path = folder / f"{ds.split}_scores.csv"
        digest = budget.sha(path)
        if model != result["files"]["final.pt"]:
            raise ValueError(folder)
        if ds.split == "test":
            budget.ha.ext.require(budget.read(folder / "test_meta.json"), folder, arm="solo",
                                  seed=int(seed), checkpoint_sha256=model, test_scores_sha256=digest)
        elif digest != result["files"][path.name]:
            raise ValueError(path)
        df = pd.read_csv(path, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
        np.testing.assert_array_equal(sorted(df.index), ds.ids)
        np.testing.assert_array_equal(df.loc[ds.ids].n_frames, [frames[i] for i in ds.ids])
        scores.append(df.loc[ds.ids].score.to_numpy(float))
        files[seed] = dict(model=model, scores=digest)
    d = np.mean(scores, axis=0)
    return np.stack([d, np.zeros_like(d)]), files


def endpoints(ds, frames):
    arms = budget.arm_names(["N", "L", "F", "P"])
    singles, sources, _ = budget.load(ds, frames, arms, ev.ROOT)
    groups, files = ev.load_scores(ds, frames, ["O", "A", "V"])
    scores = {arm: singles[arm] for arm in (*arms, "Ld", "Nd")}
    scores.update({f"Oseed{s}": groups["O"][s] for s in ("1", "2")})
    scores.update({arm+"3": groups[arm]["ensemble"] for arm in ("O", "A", "V")})
    scores["plain3"], files["plain"] = plain(ds, frames)
    for arm in ("O", "V"):
        np.testing.assert_array_equal(scores[arm], groups[arm]["0"])
    files.update({arm: {"0": sources[arm]} for arm in ("N", "L", "F", "P")})
    return scores, files


def mean_logits(ds, family, scores, params, folds=None):
    """A nonlinear mean logit is a pair predictor, not a single chart score."""
    if (ds.split == "val") != (folds is not None):
        raise ValueError("Only validation uses cross-fitted predictions")
    logits = {k: np.zeros(len(ds.y)) for k in ("bt", "sat")}
    parts = budget.cv.family_folds(ds, family) if folds is not None else [(None, None, slice(None))]
    for member in ("O", "Oseed1", "Oseed2"):
        diff = ev.oriented(ds, scores[member])
        for name, _, held in parts:
            if name and not len(held):
                continue
            par = folds[member][name] if name else params[member]
            for k, z in budget.ha.predict(diff[held], par).items():
                logits[k][held] += z / 3
    fields = {f"Ologit.{k}": np.logaddexp(0., z)-ds.y*z for k, z in logits.items()}
    fields["Ologit.acc"] = ((1+np.sign(logits["sat"]))/2 == ds.y).astype(float)
    return fields


def near_threshold(ds):
    """Restrict an existing dan evaluation to both accuracies within 1 pp of 96.5%."""
    rows = ds.rows
    i, j = np.concatenate([idx[np.array(np.triu_indices(len(idx), 1))]
                           for idx in rows.groupby("player_id", sort=False).indices.values()
                           if len(idx) > 1], axis=1)
    loss = rows.loss.to_numpy(float)
    passed = loss <= np.log1p(-.965)
    keep = passed[i] != passed[j]
    i, j = i[keep], j[keep]
    index = rows.beatmap_id.map(ds.pos).to_numpy()
    np.testing.assert_array_equal(index[i], ds.ia)
    np.testing.assert_array_equal(index[j], ds.ib)
    np.testing.assert_array_equal(passed[i], ds.y)
    near = (loss <= np.log1p(-.955)) & (loss >= np.log1p(-.975))
    return near[i] & near[j]


def summarize(ds, family, values, dan):
    comparisons = [(a+"."+k, b+"."+k) for a, b in CONTRASTS for k in ("sat", "acc")]
    masks = {"all": np.ones(len(ds.y), bool)}
    if dan:
        masks["near"] = near_threshold(ds)
    return {key: ev.paired(ds, family, mask, values, comparisons, budget.ha.study.DRAWS)
            for key, mask in masks.items()}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = p4.ChartCache().frames
    families = p4.chart_table().beatmapset_id
    calibration = dict(protocol=p4.PROTOCOL, manifest=budget.sha(p4.SPLIT_INFO),
                       script=budget.sha(Path(__file__)), easy_mass=easy_mass(), modes={})
    for mode, dan in budget.MODES.items():
        ds = p4.evaluation("val", dan=dan)
        family = families.loc[ds.ids].to_numpy()
        scores, sources = endpoints(ds, frames)
        values, params, folds = budget.validate(ds, family, scores)
        values.update(mean_logits(ds, family, scores, params, folds))
        groups = summarize(ds, family, values, dan)
        calibration["modes"][mode] = dict(files=sources, parameters=params, folds=folds, groups=groups)
        print("Validation OOF", mode, groups["all"]["metrics"], flush=True)
    path = OUT / "val_fit.json"
    ev.write(path, calibration)
    frozen = budget.read(path)
    results = dict(val_sha256=budget.sha(path), modes={})
    reference = budget.read(ev.ROOT / "eval/OABCURV/heldout.json")["tests"]["old"]
    for mode, dan in budget.MODES.items():
        ds = p4.evaluation("test", dan=dan)
        family = families.loc[ds.ids].to_numpy()
        scores, sources = endpoints(ds, frames)
        fit = frozen["modes"][mode]
        for arm, files in sources.items():
            for seed, meta in files.items():
                if meta["model"] != fit["files"][arm][seed]["model"]:
                    raise ValueError(f"Different test model for {arm}/{seed}")
        values = {}
        for arm, pred in scores.items():
            fields = budget.losses(ev.oriented(ds, pred), ds.y, fit["parameters"][arm])
            values.update({arm+"."+k: v for k, v in fields.items()})
        values.update(mean_logits(ds, family, scores, fit["parameters"]))
        groups = summarize(ds, family, values, dan)
        baseline = reference[mode]["calibrated"]["old"]["ensemble"]["all"]["metrics"]
        for arm in ("O", "A", "V"):
            for k in budget.METRICS:
                np.testing.assert_allclose(groups["all"]["metrics"][arm+"3."+k], baseline[arm+"."+k],
                                           atol=2e-11, rtol=0.)
        results["modes"][mode] = dict(files=sources, groups=groups)
        print("Test", mode, groups["all"]["metrics"], flush=True)
        del values
    ev.write(OUT / "heldout.json", results)


if __name__ == "__main__":
    run()
