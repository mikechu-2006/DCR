"""Paired, validation-only comparison of hard BT and training-Oracle supervision.

Each seed contributes one separately family-cross-fitted NLL. The same full
hard-label, record-weighted BT objective (beta one) scores every training run.
All score residuals use one train-wide record-weighted offset per student.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_teacher as teacher  # noqa: E402
from scripts import cnn_sv35_seed_lr_summary as ctrl  # noqa: E402
from scripts import cnn_sv35_seed_tail_summary as audit  # noqa: E402

job, study, avg = ctrl.job, ctrl.study, ctrl.budget.avg
ROOT, SEEDS = teacher.ROOT, ctrl.SEEDS
ARMS = ("bt", "mse", "soft")
STAGES = ("warm", "joint")
PHASES = {"warm": STAGES[:1], "all": STAGES, "extended": (*STAGES, "continue")}


def output_path(phase):
    return ROOT / ("summary" if phase == "all" else f"summary_{phase}")


def arms_at(stage):
    # The BT reference has exactly one continuation under the same schedule.
    return ARMS[1:] if stage == "continue" else ARMS


def endpoint_mass(full, values, n):
    """Charge half the weighted pair quantity to each endpoint."""
    weighted = full.weight * (0.5 * values)
    return np.bincount(full.a, weights=weighted, minlength=n) + np.bincount(
        full.b, weights=weighted, minlength=n
    )


def teacher_targets(full, scores, core):
    """Keep original outcomes outside the main strongly connected component."""
    inside = core[full.a] & core[full.b]
    diff = scores[full.b] - scores[full.a]
    q = np.where(inside, expit(diff), full.y)
    original_loss = np.logaddexp(0.0, diff) - full.y * diff
    coeff = full.weight * (q - full.y)
    residual = (
        np.bincount(full.b, weights=coeff, minlength=len(scores))
        - np.bincount(full.a, weights=coeff, minlength=len(scores))
    ) / full.weight.sum()
    metrics = dict(
        core=int(core.sum()),
        separated=int((~inside).sum()),
        separated_mass=avg(~inside, full.weight),
        bt_infimum_estimate=avg(original_loss * inside, full.weight),
        finite_nll=avg(original_loss, full.weight),
        residual_l1=float(np.abs(residual).sum()),
    )
    return q, residual, metrics


def read_teacher(data):
    source = ROOT / "teacher.csv"
    meta = job.read(ROOT / "teacher.json")
    if (
        meta["sha256"] != ctrl.digest(source)
        or meta["script"] != ctrl.digest(teacher.__file__)
        or meta["train_rows"] != job.p4.manifest()["coverage"]["train"]["rows_sha256"]
        or meta["pairs"] != len(data.full.y)
        or meta["charts"] != len(data.chart_ids)
    ):
        raise ValueError("Teacher provenance mismatch")
    df = pd.read_csv(source, float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True
    )
    np.testing.assert_array_equal(np.sort(df.index), data.chart_ids)
    df = df.loc[data.chart_ids]
    if not df.core.isin((0, 1)).all() or not np.isfinite(df.score).all():
        raise ValueError("Invalid teacher scores or component flags")
    scores, core = df.score.to_numpy(), df.core.to_numpy(bool)
    q, residual, metrics = teacher_targets(data.full, scores, core)
    for name, value in metrics.items():
        np.testing.assert_allclose(value, meta[name], rtol=0, atol=1e-10)
    if metrics["residual_l1"] > 1e-6:
        raise ValueError("Teacher has a large score-equation residual")
    counts = np.bincount(data.chart, minlength=len(scores))
    np.testing.assert_allclose(
        endpoint_mass(data.full, 1.0, len(scores)), counts, atol=1e-7, rtol=0
    )
    return (scores, core, q, residual, counts), meta


def fit_metrics(full, inputs, student):
    """Score against true outcomes, soft outcomes, and the finite scalar teacher."""
    scores, core, q, residual, counts = inputs
    z = student[full.b] - student[full.a]
    normalizer = np.logaddexp(0.0, z)
    pair_loss = normalizer - full.y * z
    train = avg(pair_loss, full.weight)
    soft = avg(normalizer - q * z, full.weight)
    # The full comparison table uses one fixed orientation. In training the
    # orientation varies, so the last-bit FP32 difference is only a diagnostic.
    soft32 = avg(normalizer - q.astype(np.float32) * z, full.weight)
    # The soft-minus-hard BCE is linear in the student scores. A stationary
    # teacher makes this vanish for every student, irrespective of capacity.
    np.testing.assert_allclose(soft - train, -(student @ residual), atol=1e-12, rtol=0)
    local = endpoint_mass(full, pair_loss, len(scores)) / counts
    np.testing.assert_allclose(avg(local, counts), train, atol=1e-11, rtol=0)
    raw = student - scores
    offset = avg(raw, counts)
    error = raw - offset
    stats = dict(
        train=train,
        soft_bce=soft,
        soft_minus_hard=soft - train,
        soft32_minus_hard=soft32 - train,
        offset=offset,
        mse=avg(error**2, counts),
        uncentered_mse=avg(raw**2, counts),
        mae=avg(abs(error), counts),
    )
    rows = []
    # Do not re-center within bins. Differences in score levels across
    # exposure bins are themselves part of the fit error.
    masks = {
        "all": counts > 0,
        "1_5": counts <= 5,
        "6_20": (counts > 5) & (counts <= 20),
        "21_100": (counts > 20) & (counts <= 100),
        "101_plus": counts > 100,
        "core": core,
        "outside": ~core,
    }
    for group, mask in masks.items():
        if not mask.any():
            continue
        mass = counts[mask]
        rows.append(
            dict(
                group=group,
                charts=int(mask.sum()),
                records=int(mass.sum()),
                share=mass.sum() / counts.sum(),
                train=avg(local[mask], mass),
                bias=avg(error[mask], mass),
                mse=avg(error[mask] ** 2, mass),
                mse_contribution=np.dot(error[mask] ** 2, mass) / counts.sum(),
                mae=avg(abs(error[mask]), mass),
            )
        )
    return stats, rows


def read_endpoint(cache, cv, data, path):
    result = path / "result.json"
    row = job.read(result)
    required = {"train_scores.csv", "val_scores.csv"}
    if not required <= row["files"].keys() or not job.check(path, row["config"]):
        raise ValueError(f"Invalid prediction files at {path}")
    train, val = audit.scores((cache,), cv, data, path, row)
    return (
        train,
        val,
        dict(result=ctrl.digest(result), state=row["state"], files=row["files"]),
    )


def pairs(stages):
    contrasts = [
        (f"{a}_{s}", "bt_joint" if s == "continue" and b == "bt" else f"{b}_{s}")
        for s in stages
        for a, b in (("mse", "bt"), ("soft", "bt"), ("mse", "soft"))
    ]
    if "joint" in stages:
        contrasts += [(f"{a}_joint", f"{a}_warm") for a in ARMS]
    if "continue" in stages:
        for arm in arms_at("continue"):
            contrasts += [
                (f"{arm}_continue", f"{arm}_warm"),
                (f"{arm}_joint", f"{arm}_continue"),
            ]
    return contrasts


def contrasts(cv, stages, values, details):
    """Difference of separately scored singles, paired over validation accounts."""
    ds = cv.val
    by_model = details.set_index(["model", "seed"]).sort_index()
    rows = []
    for metric in ("oof", "raw"):
        losses = {key: scores[metric] for key, scores in values.items()}
        comparisons = pairs(stages)
        intervals = study.account_intervals(
            ds.account, ds.weight, losses, comparisons, study.DRAWS
        )
        sensitivity = study.leave_family(
            cv.family[ds.ia], cv.family[ds.ib], ds.weight, losses, comparisons
        )
        for treatment, reference in comparisons:
            key = f"{treatment}-{reference}"
            lo, hi = intervals[key]
            delta = avg(losses[treatment] - losses[reference], ds.weight)
            a, b = by_model.loc[treatment], by_model.loc[reference]
            paired = a[metric] - b[metric]
            np.testing.assert_allclose(paired.mean(), delta, rtol=0, atol=1e-12)
            rows.append(
                dict(
                    model=treatment,
                    reference=reference,
                    metric=metric,
                    delta=delta,
                    account_lo=lo,
                    account_hi=hi,
                    **sensitivity[key],
                    **{f"delta_{s}": paired.loc[s] for s in SEEDS},
                    train_delta=(a.train - b.train).mean(),
                    mse_delta=(a.mse - b.mse).mean(),
                    raw_gap_delta=(a.raw - b.raw - a.train + b.train).mean(),
                )
            )
    return pd.DataFrame(rows)


def analyze(cv, data, cache, stages):
    if cv.val.split != "val":
        raise ValueError("Expected validation set")
    coverage = job.p4.manifest()["coverage"]
    if (
        len(data.full.y) != coverage["train"]["pairs"]
        or len(cv.val.y) != coverage["val"]["pairs"]
        or len(cv.val.ids) != coverage["val"]["charts"]
        or len(data.all_charts) != coverage["train"]["charts"]
    ):
        raise ValueError("Incomplete train/val data")
    inputs, info = read_teacher(data)
    values, logs = {}, {}
    details, summary, exposure = [], [], []
    for stage in stages:
        for arm in arms_at(stage):
            key = f"{arm}_{stage}"
            stats, valid = [], []
            label = dict(model=key, arm=arm, stage=stage)
            for seed in SEEDS:
                path = ROOT / str(seed) / arm / stage
                x, v, logs[f"{seed}/{arm}/{stage}"] = read_endpoint(
                    cache, cv, data, path
                )
                train, groups = fit_metrics(data.full, inputs, x)
                valid.append(v)
                stats.append(train)
                exposure.extend(dict(**label, seed=seed, **g) for g in groups)
            metrics, _ = ctrl.budget.val_row(cv, np.stack(valid))
            values[key] = metrics
            for seed in SEEDS:
                raw = avg(metrics[f"raw_{seed}"], cv.val.weight)
                oof = avg(metrics[f"oof_{seed}"], cv.val.weight)
                stats[seed].update(raw=raw, oof=oof, raw_gap=raw - stats[seed]["train"])
                details.append(dict(**label, seed=seed, **stats[seed]))
            frame = pd.DataFrame(stats)
            summary.append(
                dict(
                    **label,
                    **frame.mean().to_dict(),
                    **{
                        f"{m}_sd": frame[m].std(ddof=1) for m in ("train", "oof", "raw")
                    },
                    oof_mean=avg(metrics["oof_mean"], cv.val.weight),
                )
            )
    details = pd.DataFrame(details)
    tables = dict(
        summary=pd.DataFrame(summary),
        details=details,
        exposure=pd.DataFrame(exposure),
        contrasts=contrasts(cv, stages, values, details),
    )
    metadata = dict(
        protocol=job.p4.PROTOCOL,
        teacher=info,
        inputs=logs,
        script=ctrl.digest(__file__),
        seeds=list(SEEDS),
        fold_seed=cv.fold_seed,
        draws=study.DRAWS,
        held_out="val",
        train_pairs=len(data.full.y),
        val_pairs=len(cv.val.y),
    )
    return tables, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=PHASES, default="all")
    selection = parser.parse_args().stage
    stages = PHASES[selection]
    dest = output_path(selection)
    for phase in stages:
        for seed in SEEDS:
            for arm in arms_at(phase):
                path = ROOT / str(seed) / arm / phase / "result.json"
                if not path.is_file():
                    raise FileNotFoundError(path)
    tables, metadata = analyze(
        ctrl.CalibrationCV(),
        ctrl.coverage.TrainingSet(job.p4.load_records("train")),
        job.p4.ChartCache(),
        stages,
    )
    dest.mkdir(exist_ok=True, parents=True)
    for key, table in tables.items():
        if not np.isfinite(table.select_dtypes("number").to_numpy()).all():
            raise ValueError(f"Nonfinite values in {key}")
        job.train.save_file(dest / f"{key}.csv", lambda p: table.to_csv(p, index=False))
    job.train.dump(dest / "metadata.json", metadata)
    print(
        tables["summary"][
            ["model", "mse", "train", "soft_minus_hard", "raw", "oof", "oof_sd"]
        ].to_string(index=False)
    )
    print(tables["contrasts"].query("metric=='oof'").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
