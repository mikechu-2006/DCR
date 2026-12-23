"""Reconstruct all Soft validation checkpoints and the influence of set 623951.

The primary paths preserve family folds, weights and calibration. For sensitivity
we also remove all comparisons touching the focal family from calibration fits,
holding the fold assignment and original record weights constant. No selection.
"""

import copy
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_full_summary as full  # noqa: E402

job, ctrl, OUT = full.job, full.ctrl, full.OUT
SEEDS, ROOT = full.SEEDS, full.run.ROOT
FOCUS = 623951
METRICS = ("oof", "raw", "oof_mean", "accuracy")
PAIRS = [
    ("soft_full", "soft_warm"),
    ("bt_full", "bt_warm"),
    ("soft_warm", "bt_warm"),
    ("soft_full", "bt_full"),
    ("soft_change", "bt_change"),
]


def checked_scores(cv, info):
    """Verify paired batches and every file against the audited endpoint manifests."""
    previous = ROOT / "summary_extended"
    bt_src = (
        pd.read_csv(previous / "provenance.csv")
        .query("arm=='bt' and stage=='warm'")
        .set_index("seed")
    )
    path, schedule = {}, []
    for seed in SEEDS:
        plan = job.p4.training_plan(seed)
        counts = np.cumsum([len(t[1]) for t in plan])
        (start, pn), (end, total) = job.base.schedules()[seed]
        if len(plan) != end or (counts[start - 1], counts[end - 1]) != (pn, total):
            raise ValueError("Unexpected warm or endpoint pair count")
        for name in ("bt_warm", "bt_full", "soft_warm", "soft_full"):
            arm, stage = name.split("_")
            sub = (
                full.archive.ROOT / str(seed)
                if name == "bt_full"
                else ROOT / str(seed) / arm / stage
            )
            digest = (
                bt_src.loc[seed, "sha"]
                if name == "bt_warm"
                else info["inputs"][f"{name}/{seed}"]["result"]
            )
            report = job.read(sub / "result.json")
            cfg = report["config"]
            if job.train.digest(sub / "result.json") != digest or not job.check(
                sub, cfg
            ):
                raise ValueError(f"Invalid endpoint manifest at {sub}")
            n = start if stage == "warm" else end
            path[name, seed] = ctrl.validate_val(cv, sub, report)
            schedule.append(dict(model=name, seed=seed, step=n, pairs=counts[n - 1]))
            if name != "soft_full":
                continue
            if cfg["steps"] != end - start or cfg["plan"] != job.train.plan_digest(
                plan[start:]
            ):
                raise ValueError("Unmatched continuation plan")
            for q in (1, 2, 3):
                local = round((end - start) * q / 4)
                at = start + local
                substep = sub / f"step{local}"
                for f in ("metrics.json", "val_scores.csv"):
                    if report["files"][f"step{local}/{f}"] != job.train.digest(
                        substep / f
                    ):
                        raise ValueError(f"Invalid intermediate file {substep / f}")
                point = f"soft_{100 + q * 50}k"
                path[point, seed] = ctrl.validate_val(
                    cv, substep, job.read(substep / "metrics.json")
                )
                schedule.append(
                    dict(model=point, seed=seed, step=at, pairs=counts[at - 1])
                )
    return path, pd.DataFrame(schedule).sort_values(["pairs", "model"])


def read_map(bid, checksum):
    data = (job.p4.history.OSU_DIR / f"{bid}.osu").read_bytes()
    if hashlib.md5(data).hexdigest() != checksum:
        raise ValueError("Chart revision differs from metadata")
    fields = dict(
        line.split(":", 1)
        for line in data.decode("utf-8-sig").splitlines()
        if line.startswith(("Title:", "Artist:", "Version:", "BeatmapSetID:"))
    )
    if int(fields["BeatmapSetID"]) != FOCUS:
        raise ValueError("Wrong family")
    return fields


def map_table(cv, values):
    ds = cv.val
    table = job.p4.chart_table().loc[ds.ids]
    rows = []
    for i in np.flatnonzero(cv.family == FOCUS):
        bid = ds.ids[i]
        row = table.loc[bid]
        if row.split != "val":
            raise ValueError("Non-validation map")
        hit = (ds.ia == i) | (ds.ib == i)

        def harder(prob):
            # Probability that this chart is harder, keeping its actual opponents.
            p = np.where(ds.ib[hit] == i, prob[hit], 1.0 - prob[hit])
            return np.average(p, weights=ds.weight[hit])

        rec = dict(
            **read_map(bid, row.checksum),
            beatmap_id=bid,
            notes=row.notes,
            duration=cv.frames[i] / 100,
            od=row.od,
            exposed=row.exposed,
            actual_harder=harder(ds.y),
            **{
                f"{name}_harder": harder(group["p_b"]) for name, group in values.items()
            },
        )
        rows.append({**rec, **summarize_group(ds, values, hit)})
    return pd.DataFrame(rows)


def summarize_group(ds, values, mask):
    summary = dict(
        pairs=int(mask.sum()),
        accounts=len(np.unique(ds.account[mask])),
        mass=ds.weight[mask].sum(),
        mass_share=ds.weight[mask].sum() / ds.weight.sum(),
    )
    if mask.any():
        summary.update(
            {
                k: np.average(v["oof"][mask], weights=ds.weight[mask])
                for k, v in values.items()
            }
        )
    return summary


def analyze():
    cv = ctrl.CalibrationCV()
    ds = cv.val
    meta = job.read(OUT / "metadata.json")
    if (
        ds.split != "val"
        or len(ds.y) != 117450
        or meta["fold_seed"] != cv.fold_seed
        or meta["protocol"] != job.p4.PROTOCOL
        or meta["held_out"] != "val"
    ):
        raise ValueError("Wrong calibration protocol")
    pred, schedule = checked_scores(cv, meta)
    left, right = cv.family[ds.ia], cv.family[ds.ib]
    hit = (left == FOCUS) | (right == FOCUS)
    masks = {
        "all": np.ones_like(hit),
        "touch": hit,
        "without": ~hit,
        "both": (left == FOCUS) & (right == FOCUS),
    }
    cv_without = copy.copy(cv)
    cv_without.folds = {
        "family": [(key, fit[~hit[fit]], ev) for key, fit, ev in cv.folds["family"]]
    }
    metrics, alt, rows = {}, {}, []
    for name in schedule.model.unique():
        x = np.stack([pred[name, s] for s in SEEDS])
        scores, _ = ctrl.budget.val_row(cv, x)
        scores["p_b"] = np.mean(
            [
                expit(
                    (v[ds.ib] - v[ds.ia])
                    * cv.crossfit(v, include_length=False)["global_beta"]
                )
                for v in x
            ],
            axis=0,
        )
        metrics[name] = scores
        alt[name], _ = ctrl.budget.val_row(cv_without, x)
        row = {k: ctrl.budget.avg(scores[k], ds.weight) for k in METRICS}
        row.update(
            {f"seed_{s}": ctrl.budget.avg(scores[f"oof_{s}"], ds.weight) for s in SEEDS}
        )
        rows.append(dict(model=name, **row))
    summary = pd.DataFrame(rows).set_index("model")
    reference = pd.read_csv(OUT / "summary.csv").set_index("model")
    past = pd.read_csv(ROOT / "summary_extended/summary.csv").set_index("model")
    reference = pd.concat([reference, past.loc[["bt_warm"]]])
    for k in ("oof", "raw", "oof_mean"):
        np.testing.assert_allclose(
            summary.loc[reference.index, k], reference[k], atol=1e-12, rtol=0
        )
    families = pd.DataFrame(
        [dict(group=g, **summarize_group(ds, metrics, m)) for g, m in masks.items()]
    )
    maps = map_table(cv, metrics)
    effects = []
    for values in (metrics, alt):
        for arm in ("soft", "bt"):
            values[arm + "_change"] = {
                k: values[arm + "_full"][k] - values[arm + "_warm"][k] for k in METRICS
            }
    for k in METRICS:
        v = {name: m[k] for name, m in metrics.items()}
        loo = ctrl.study.leave_family(left, right, ds.weight, v, PAIRS)
        intervals = ctrl.study.account_intervals(
            ds.account, ds.weight, v, PAIRS, ctrl.study.DRAWS
        )
        excl = ctrl.study.account_intervals(
            ds.account[~hit],
            ds.weight[~hit],
            {name: arr[~hit] for name, arr in v.items()},
            PAIRS,
            ctrl.study.DRAWS,
        )
        for a, b in PAIRS:
            diff = v[a] - v[b]
            key = a + "-" + b
            before = np.average(diff, weights=ds.weight)
            remove = np.average(diff[~hit], weights=ds.weight[~hit])
            without_refit = np.average(
                (alt[a][k] - alt[b][k])[~hit], weights=ds.weight[~hit]
            )
            mass = ds.weight[hit].sum() / ds.weight.sum()
            touch = np.average(diff[hit], weights=ds.weight[hit])
            np.testing.assert_allclose(
                before, touch * mass + remove * (1 - mass), atol=1e-12, rtol=0
            )
            low, high = intervals[key]
            effects.append(
                dict(
                    model=a,
                    reference=b,
                    metric=k,
                    delta=before,
                    account_lo=low,
                    account_hi=high,
                    **loo[key],
                    delta_touch=touch,
                    contribution=touch * mass,
                    delta_without=remove,
                    without_lo=excl[key][0],
                    without_hi=excl[key][1],
                    delta_without_refit=without_refit,
                )
            )
    effects = pd.DataFrame(effects)
    check = pd.read_csv(OUT / "contrasts.csv").set_index("metric")
    cols = ["delta", "account_lo", "account_hi", "min", "max"]
    paired = effects.query("model=='soft_full' and reference=='bt_full'").set_index(
        "metric"
    )
    common = paired.index.intersection(check.index)
    np.testing.assert_allclose(
        paired.loc[common, cols], check.loc[common, cols], atol=1e-12, rtol=0
    )
    return dict(
        summary=summary.reset_index(),
        schedule=schedule,
        effects=effects,
        family=families,
        maps=maps,
    )


if __name__ == "__main__":
    for key, frame in analyze().items():
        frame.to_csv(OUT / f"path_{key}.csv", index=False)
        if key == "effects":
            frame = frame.query("metric=='oof'")
        print(frame.round(7).to_string(index=False))
