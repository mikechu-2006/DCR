"""SV35 validation only. Compare three-network mixtures at fixed seed exposure.

Run after collecting augmented S and L. Use --controls-only for MA and HA alone.
The primary comparison averages *losses* over the six seed assignments. It never
averages predictions across assignments, nor selects one on validation.
"""

import argparse
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_calibration import CalibrationCV, _sha, make_folds, p4, study  # noqa: E402
from scripts.cnn_sv35_equiv_summary import require  # noqa: E402

OUT = p4.RUN_DIR / "equiv/readout"
SEEDS = study.SEEDS
CODES = dict(M="MA", H60="HA", S="S", L="L")


def endpoint(cv, arm, seed):
    """Check the same augmentation and 100k + 200k plan for all four arms."""
    manifest = p4.manifest()["plans"][str(seed)]
    steps, views = manifest["end"]
    cut, warm_views = manifest["warm"]
    code = CODES[arm]
    archived = code in ("HA", "MA")
    base = OUT.parent / code / str(seed) if archived else OUT / code / str(seed)
    folder = base / "joint" if archived else base
    warm = (OUT.parent / "HA" / str(seed) if arm == "S" else base) / "warm"
    warm_sha = _sha(warm / "final.pt")
    row = json.loads((folder / "result.json").read_text())
    cfg = row["config"]
    parent = json.loads((warm / "result.json").read_text())
    # HA and MA archive the same training plan slices. Only read validation scores.
    ref = OUT.parent / "HA" / str(seed)
    reference = {
        s: json.loads((ref / s / "result.json").read_text())["config"]
        for s in ("warm", "joint")
    }
    common = dict(
        protocol=p4.PROTOCOL,
        seed=seed,
        precision="bf16",
        power=2,
        scale=0.4,
        objective="bt",
        od_input="head",
        sv=False,
        end_lr=0.1,
        schedule=manifest["sha256"],
        stats=_sha(study.ROOT / "stats.json"),
        events=reference["joint"]["events"],
        max_frames=480000,
        c2=False,
        relative=False,
        jitter=True,
        random_mirror=True,
        mirror_prob=0.5,
        phase_ms=20,
        soft=False,
        soft_pool=False,
        views_per_chart=1,
    )
    require(
        parent["config"],
        warm,
        **common,
        stage="warm",
        code="HA" if arm == "S" else code,
        arm="S" if arm == "H60" else arm,
        steps=cut,
        views=warm_views,
        offset=0,
        parameters=503490,
        plan=reference["warm"]["plan"],
    )
    require(parent["files"], warm, **{"final.pt": warm_sha})
    require(
        cfg,
        folder,
        **common,
        code=code,
        arm=arm,
        stage="joint",
        warm=warm_sha,
        steps=steps - cut,
        views=views - warm_views,
        offset=cut,
        plan=reference["joint"]["plan"],
        parameters=578274 if arm == "H60" else 503490,
    )
    if not archived:
        digest = _sha(Path(__file__).with_name("cnn_sv35_scale_train.py"))
        require(cfg, folder, total_views=views, script=digest, initial=parent["state"])
        if arm == "L":
            require(parent["config"], warm, script=digest, total_views=warm_views)
    path = folder / "val_scores.csv"
    sha = _sha(path)
    require(row["files"], folder, **{"val_scores.csv": sha})
    scores = cv.read_scores(path)
    mapping = dict(zip(cv.val.ids, scores, strict=True))
    for name, beta in (("val", None), ("unscaled", 1.0)):
        for k, v in cv.val.evaluate(mapping, beta=beta).items():
            np.testing.assert_allclose(v, row[name][k], atol=1e-9, rtol=1e-9)
    return scores, dict(
        val_scores_sha256=sha,
        result_sha256=_sha(folder / "result.json"),
        views=views,
        source=str(folder.relative_to(p4.RUN_DIR)),
    )


def assignments(arms):
    """Each mixture uses each seed once. A homogeneous trio has no duplicates."""
    if len(arms) != 3:
        raise ValueError("Expected three members")
    if len(set(arms)) == 1:
        return {arms[0]: tuple(zip(arms, SEEDS))}
    return {
        "+".join(f"{a}{s}" for a, s in zip(arms, order)): tuple(zip(arms, order))
        for order in permutations(SEEDS)
        if all(order[i] < order[j] for i in range(3) for j in range(i+1, 3) if arms[i] == arms[j])
    }


def logits(cv, scores):
    if cv.val.split != "val":
        raise ValueError("Expected validation only")
    fit = cv.crossfit(scores, by="family", include_length=False)
    return fit["global_beta"] * (scores[cv.val.ib] - scores[cv.val.ia])


def metrics(z, y):
    return np.stack((np.logaddexp(0.0, z) - y * z, (np.sign(z) + 1) / 2 == y))


def predictions(cv, raw, recipes):
    """Pair-level [loss, correct] matrices for the two calibration orders."""
    calibrated = {k: logits(cv, v) for k, v in raw.items()}
    results = {"raw_mean": {}, "logit_mean": {}}
    groups = {}
    for name, arms in recipes.items():
        groups[name] = assignments(arms)
        for tag, members in groups[name].items():
            pooled = np.mean([raw[k] for k in members], axis=0)
            z = np.mean([calibrated[k] for k in members], axis=0)
            results["raw_mean"][tag] = metrics(logits(cv, pooled), cv.val.y)
            results["logit_mean"][tag] = metrics(z, cv.val.y)
    for points in results.values():
        for name, tags in groups.items():
            points[name] = np.mean([points[k] for k in tags], axis=0)
        for name, arms in recipes.items():
            if len(groups[name]) > 1:
                points[name + "_same"] = np.mean([points[k] for k in arms], axis=0)
    return results, groups


def contrasts(recipes, groups):
    """Paired deltas for designs, plus the canonical seed assignment."""
    pairs = [(a, "H60") for a in recipes if a != "H60"]
    for name, arms in recipes.items():
        if len(groups[name]) == 1:
            continue
        canonical = next(iter(groups[name]))
        for ref in (*arms, "H60", name + "_same"):
            pairs.extend([(name, ref), (canonical, ref)])
    return list(dict.fromkeys(pairs))


def summarize(cv, points, groups, pairs):
    ds = cv.val
    out = {}
    names = list(dict.fromkeys(name for p in pairs for name in p))
    for cell in ("all", *study.CELLS):
        mask = cv.masks[cell]
        w = ds.weight[mask]
        row = dict(
            pairs=int(mask.sum()),
            mass=float(w.sum() / ds.weight.sum()),
            estimates={},
            contrasts={},
        )
        for i, metric in enumerate(("nll", "accuracy")):
            values = {k: v[i, mask] for k, v in points.items()}
            means = {k: float(np.average(v, weights=w)) for k, v in values.items()}
            for k, v in means.items():
                row["estimates"].setdefault(k, {})[metric] = v
            for name, tags in groups.items():
                if len(tags) > 1:
                    vals = [means[t] for t in tags]
                    row["estimates"][name][metric + "_range"] = [min(vals), max(vals)]
            paired = {k: values[k] for k in names}
            intervals = study.account_intervals(
                ds.account[mask], w, paired, pairs, study.DRAWS
            )
            leave = study.leave_family(
                cv.family[ds.ia[mask]], cv.family[ds.ib[mask]], w, paired, pairs
            )
            for a, b in pairs:
                key = a + "-" + b
                row["contrasts"].setdefault(key, {})[metric] = dict(
                    delta=means[a] - means[b],
                    account95=intervals[key],
                    leave_family=leave[key],
                )
        out[cell] = row
    return out


def run(controls_only=False, dan=False):
    cv = CalibrationCV()
    raw, sources = {}, {}
    recipes = {}
    for arm in CODES:
        if controls_only and arm in ("S", "L"):
            continue
        recipes[arm] = (arm,) * 3
        for seed in SEEDS:
            raw[arm, seed], sources[f"{arm}_{seed}"] = endpoint(cv, arm, seed)
    if not controls_only:
        recipes["SML"] = ("S", "M", "L")
        # Post-hoc diagnostic on the two strongest homogeneous ensembles.
        recipes["LLH"] = ("L", "L", "H60")
        recipes["LHH"] = ("L", "H60", "H60")
    if dan:
        subset = p4.evaluation("val", dan=True)
        if subset.ids != cv.val.ids:
            raise ValueError("Inconsistent chart order")
        cv.val = subset
        cv.folds = {"family": list(make_folds(subset, cv.family, "family", cv.fold_seed))}
        cv.masks = study.duration_masks(subset, cv.frames)
    results, groups = predictions(cv, raw, recipes)
    pairs = contrasts(recipes, groups)
    return dict(
        protocol=p4.PROTOCOL,
        split="val",
        dan=dan,
        calibration="5 chart-family folds, both endpoints excluded",
        fold_seed=cv.fold_seed,
        account_draws=study.DRAWS,
        sources=sources,
        primary="raw_mean",
        recipes={k: list(v) for k, v in groups.items()},
        augmentation="Random left/right reflection and random 0-19ms offset on all arms",
        mixture="Mean metrics over unique seed assignments. LLH and LHH are post-hoc.",
        control="Suffix _same averages homogeneous ensemble metrics by architecture multiplicity",
        **{mode: summarize(cv, p, groups, pairs) for mode, p in results.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls-only", action="store_true")
    parser.add_argument("--dan", action="store_true")
    args = parser.parse_args()
    report = run(args.controls_only, args.dan)
    OUT.mkdir(parents=True, exist_ok=True)
    filename = "multiscale_controls.json" if args.controls_only else "multiscale.json"
    if args.dan:
        filename = filename.replace(".json", "_dan.json")
    (OUT / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, tags in report["recipes"].items():
        for tag in [name] if len(tags) == 1 else [name, *tags, name + "_same"]:
            print(
                tag,
                *(
                    report[mode]["all"]["estimates"][tag]
                    for mode in ("raw_mean", "logit_mean")
                ),
            )
