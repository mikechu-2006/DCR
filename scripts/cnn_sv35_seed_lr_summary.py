"""Training-only objectives and validation-only LR contrasts for paired H60 runs.

Use --stage original for the 100k starts or --stage continued for the 300k starts.
The default all stage writes seeds/lr_summary/{validation,train,contrasts,
seed_deltas,rates}.csv and report.json. Partial runs get their own subdirectory.
"""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_lr as lr, cnn_sv35_seed_budget as budget  # noqa: E402
from scripts.cnn_sv35_calibration import CalibrationCV, study  # noqa: E402

job, coverage, SEEDS = lr.job, budget.coverage, budget.SEEDS
OUT = job.ROOT / "lr_summary"
ORIGINAL = ("baseline", "half", "double")
CONTINUED = ("fresh", "cold", "hot", "anneal")
STAGES = dict(original=ORIGINAL, continued=CONTINUED, all=ORIGINAL + CONTINUED)
METRICS = (
    "oof",
    "raw",
    "shape_var",
    "raw_var",
    "accuracy",
    "disagree",
    "oof_mean",
    "oof_gain",
    "score_avg_refit",
    "refit_gain",
)
digest = job.train.digest


def folder(arm, s):
    return (lr.ROOT if arm in lr.ARMS else job.ROOT) / str(s) / arm


def rates(arm, n):
    """Return the actual multiplier schedule, including the two historical references."""
    if arm == "baseline":
        return np.array([lr.original(i, n) for i in range(n)])
    if arm == "fresh":
        return np.full(n, 0.1)
    return np.array([lr.rate(arm, i, n) for i in range(n)])


def match_config(cfg, expected):
    # Python 3.12+ compensated float summation can change the final few bits.
    x = dict(cfg)
    if "average_multiplier" in expected and math.isclose(
        x.get("average_multiplier", math.nan),
        expected["average_multiplier"],
        rel_tol=1e-12,
    ):
        x["average_multiplier"] = expected["average_multiplier"]
    if x != expected:
        wrong = sorted(
            k
            for k in x.keys() | expected.keys()
            if k not in x or k not in expected or x[k] != expected[k]
        )
        raise ValueError(f"Unmatched LR control: {wrong}")


def manifest_files(arm, steps):
    files = {"train_scores.csv", "val_scores.csv"}
    if arm != "baseline":
        files.add("final.pt")
    for i in steps:
        files.update({f"step{i}/metrics.json", f"step{i}/val_scores.csv"})
    return files


def validate_manifest(path, expected):
    row = job.read(path / "result.json")
    cfg = row["config"]
    match_config(cfg, expected)
    if set(row["files"]) != manifest_files(
        expected["arm"], expected["intermediate"]
    ) or not job.check(path, cfg):
        raise ValueError(f"Missing or unexpected artifact at {path}")
    return row


def validate_val(cv, path, report):
    values = cv.read_scores(path / "val_scores.csv")
    scores = dict(zip(cv.val.ids, values, strict=True))
    for key, beta in (("val", None), ("unscaled", 1.0)):
        for k, v in cv.val.evaluate(scores, beta=beta).items():
            np.testing.assert_allclose(v, report[key][k], rtol=0, atol=1e-9)
    if not math.isfinite(report["od_slope"]) or len(report["state"]) != 64:
        raise ValueError(f"Invalid snapshot at {path}")
    return values


def expected_config(arm, source, warm, sha, n, additional):
    if arm == "baseline":
        return dict(
            source,
            arm=arm,
            steps=0,
            additional=0,
            sha=job.train.plan_digest([]),
            script=digest(job.__file__),
            intermediate=[],
        )
    starts = warm if arm in lr.SCALED else source
    result = dict(
        starts,
        arm=arm,
        steps=n,
        additional=additional,
        sha=sha,
        script=digest(job.__file__),
        intermediate=[round(n * i / 4) for i in (1, 2, 3)],
    )
    if arm in lr.ARMS:
        mult = rates(arm, n)
        result.update(
            script=digest(lr.__file__),
            trainer=digest(job.__file__),
            average_multiplier=float(mult.mean()),
            last_multiplier=float(mult[-1]),
        )
    return result


def endpoint(path, row, model, archive):
    """Check trained weights and verify the optional last optimizer state when collected."""
    cfg = row["config"]
    if cfg["arm"] == "baseline":
        if (
            row["files"]["val_scores.csv"] != digest(archive / "val_scores.csv")
            or row["state"] != cfg["start"]
        ):
            raise ValueError(f"Baseline does not match H60 at {path}")
    else:
        saved = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
        if saved["config"] != cfg:
            raise ValueError(f"Endpoint configuration mismatch at {path}")
        model.load_state_dict(saved["model"])
    if (
        job.rf.old.state_digest(model) != row["state"]
        or model.od_slope.item() != row["od_slope"]
        or model.local.conv1.weight[:, 12:].count_nonzero()
    ):
        raise ValueError(f"Endpoint weight mismatch at {path}")
    latest = path / "latest.pt"
    if latest.exists() and cfg["steps"]:
        cp = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(cp["model"])
        opt = cp["optimizer"]
        end = cfg["steps"] + cfg.get("origin_steps", 0)
        mult = rates(cfg["arm"], cfg["steps"])[-1]
        if (
            cp["config"] != cfg
            or cp["step"] != cfg["steps"]
            or job.rf.old.state_digest(model) != row["state"]
            or {int(o["step"].item()) for o in opt["state"].values()} != {end}
            or not all(
                math.isclose(g["lr"], g["base_lr"] * mult) for g in opt["param_groups"]
            )
        ):
            raise ValueError(f"Optimizer state mismatch at {latest}")
        return digest(latest)
    return None


def read_inputs(cv, data, stages, ext, arms):
    if cv.val.split != "val":
        raise ValueError("Validation outcomes only")
    val, training, logs, rate_rows = {}, {}, {}, []
    for s in SEEDS:
        ctx = job.base.prepare(s)
        model, opt, source = job.load_start(ctx, "cpu")
        warm_model, orig = job.base.initialize(ctx, "H60", "joint")
        archive = job.base.OUTPUT / str(s) / "H60"
        if (
            job.read(archive / "config.json") != orig
            or orig["seed"] != s
            or orig["field"] != 6001
            or orig["sv"]
            or orig["od_input"] != "head"
            or orig["scale"] != 0.4
            or {g["base_lr"] for g in opt.param_groups} != {1e-4, 3e-4}
        ):
            raise ValueError(
                "Expected original H60, no SV, OD readout and joint LR groups"
            )
        warm = dict(
            checkpoint=orig["warm_sha256"],
            start=job.rf.old.state_digest(warm_model),
            seed=s,
            source=orig["schedule_sha256"],
            views=job.base.schedules()[s][0][1],
        )
        for arm in arms:
            phase, plan = ("joint", "replay") if arm in ORIGINAL else ("fresh", "fresh")
            exposure = stages[phase][s]
            n = exposure.steps
            if n != source["origin_steps"]:
                raise ValueError("Wrong optimizer duration")
            expected = expected_config(
                arm, source, warm, ext[s][plan], n, len(exposure.train.y)
            )
            path = folder(arm, s)
            row = validate_manifest(path, expected)
            latest = endpoint(path, row, model, archive)
            for q, step in enumerate(expected["intermediate"], 1):
                sub = path / f"step{step}"
                val[arm, q, s] = validate_val(cv, sub, job.read(sub / "metrics.json"))
            val[arm, 4, s] = validate_val(cv, path, row)
            df = pd.read_csv(
                path / "train_scores.csv", float_precision="round_trip"
            ).set_index("beatmap_id", verify_integrity=True)
            np.testing.assert_array_equal(np.sort(df.index), data.all_charts)
            np.testing.assert_array_equal(
                df.n_frames, [ctx[0].frames[i] for i in df.index]
            )
            if not np.isfinite(df.score).all():
                raise ValueError("Nonfinite training score")
            training[arm, s] = df.loc[data.chart_ids, "score"].to_numpy()
            logs[f"{s}_{arm}"] = dict(
                result=digest(path / "result.json"),
                files=row["files"],
                state=row["state"],
                runtime=row["runtime"],
                config=row["config"],
                optimizer_end_sha=latest,
                archive=digest(archive / "config.json"),
            )
            mult = rates(arm, n)
            for q, step in enumerate([round(n * i / 4) for i in (1, 2, 3, 4)], 1):
                rate_rows.append(
                    dict(
                        model=arm,
                        seed=s,
                        quarter=q,
                        step=step,
                        phase=phase,
                        mean_multiplier=mult.mean(),
                        first_multiplier=mult[0],
                        multiplier=mult[step - 1],
                        cnn_lr=1e-4 * mult[step - 1],
                        attention_od_lr=3e-4 * mult[step - 1],
                        validation_saved=(arm, q, s) in val,
                    )
                )
    return val, training, logs, pd.DataFrame(rate_rows)


def pairs(arms):
    return [(a, "baseline" if a in ORIGINAL else "fresh") for a in arms if a in lr.ARMS]


def validation(cv, val, arms):
    ds = cv.val
    if ds.split != "val":
        raise ValueError("Validation outcomes only")
    rows = []
    all_values = {}
    for a in arms:
        for q in (4,) if a == "baseline" else (1, 2, 3, 4):
            scores = np.stack([val[a, q, s] for s in SEEDS])
            values, shape = budget.val_row(cv, scores)
            values["refit_gain"] = values["oof"] - values["score_avg_refit"]
            # Each seed contributes a squared centered residual, not a standalone variance.
            for s in SEEDS:
                values[f"shape_contrib_{s}"] = shape[s] ** 2
                values[f"accuracy_{s}"] = (
                    np.sign(scores[s, ds.ib] - scores[s, ds.ia]) + 1
                ) / 2 == ds.y
            for group in ("all", "both_long", "zero", "LL"):
                m = cv.masks[group]
                rec = {k: budget.avg(v[m], ds.weight[m]) for k, v in values.items()}
                rows.append(dict(model=a, quarter=q, group=group, **rec))
            if q == 4:
                all_values[a] = values
    return pd.DataFrame(rows), all_values


def contrasts(cv, values, arms, comparisons=None):
    """Conditional endpoint contrasts with the matching reference and fixed calibration."""
    ds = cv.val
    if comparisons is None:
        comparisons = pairs(arms)
    out = []
    for k in METRICS:
        by_arm = {a: values[a][k].astype(float) for a in arms}
        ci = study.account_intervals(
            ds.account, ds.weight, by_arm, comparisons, study.DRAWS
        )
        loo = study.leave_family(
            cv.family[ds.ia], cv.family[ds.ib], ds.weight, by_arm, comparisons
        )
        for a, b in comparisons:
            key = a + "-" + b
            low, high = ci[key]
            out.append(
                dict(
                    model=a,
                    reference=b,
                    metric=k,
                    value=budget.avg(by_arm[a], ds.weight),
                    control=budget.avg(by_arm[b], ds.weight),
                    delta=budget.avg(by_arm[a] - by_arm[b], ds.weight),
                    account_lo=low,
                    account_hi=high,
                    **loo.get(key, {}),
                )
            )
    return pd.DataFrame(out)


def differences(table, train, arms):
    end = table.query("group=='all' and quarter==4").set_index("model")
    samples = train.set_index(["model", "seed", "sample"])
    rows = []
    for a, b in pairs(arms):
        for s in SEEDS:
            diff = {
                key: end.loc[a, f"{key}_{s}"] - end.loc[b, f"{key}_{s}"]
                for key in ("oof", "raw", "accuracy", "shape_contrib")
            }
            for group in ("full", "joint", "fresh"):
                diff[f"train_{group}"] = (
                    samples.loc[(a, s, group), "nll"]
                    - samples.loc[(b, s, group), "nll"]
                )
            rows.append(dict(model=a, reference=b, seed=s, **diff))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="all")
    stage = parser.parse_args().stage
    arms = STAGES[stage]
    out = OUT if stage == "all" else OUT / stage
    absent = [
        f"{s}/{a}"
        for s in SEEDS
        for a in arms
        if not (folder(a, s) / "result.json").is_file()
    ]
    if absent:
        raise FileNotFoundError(f"Missing requested endpoints: {', '.join(absent)}")
    cv = CalibrationCV()
    data = coverage.TrainingSet(job.p4.load_records("train"))
    stages, ext = coverage.reconstruct(data)
    val, training, records, schedule = read_inputs(cv, data, stages, ext, arms)
    train = budget.train_rows(training, arms, data, stages)
    table, values = validation(cv, val, arms)
    effect = contrasts(cv, values, arms)
    deltas = differences(table, train, arms)
    for key, perseed in (
        ("oof", "oof"),
        ("shape_var", "shape_contrib"),
        ("raw", "raw"),
        ("accuracy", "accuracy"),
    ):
        ref = effect[effect.metric == key].set_index("model").delta.sort_index()
        np.testing.assert_allclose(
            ref, deltas.groupby("model")[perseed].mean().sort_index(), atol=1e-12
        )
    out.mkdir(exist_ok=True, parents=True)
    if stage == "all":
        # Compare extension endpoints with stopping at 300k, not just with a
        # constant-LR 500k run. Also separate the two lower final rates.
        extra = [(a, "baseline") for a in CONTINUED] + [("anneal", "cold")]
        contrasts(cv, values, arms, extra).to_csv(out / "extension.csv", index=False)
    for name, frame in (
        ("validation", table),
        ("train", train),
        ("contrasts", effect),
        ("seed_deltas", deltas),
        ("rates", schedule),
    ):
        frame.to_csv(out / f"{name}.csv", index=False)
    job.train.dump(
        out / "report.json",
        dict(
            stage=stage,
            inputs=records,
            seed=list(SEEDS),
            fold_seed=cv.fold_seed,
            validation_pairs=len(cv.val.y),
            train_pairs=len(data.full.y),
            bootstrap=study.DRAWS,
            contrasts=effect.to_dict("records"),
        ),
    )
    print("Results", out)
    print(
        train[train["sample"].isin(["full", "joint", "fresh"])]
        .pivot_table(values="nll", index="model", columns="sample")
        .round(6)
    )
    print(
        table.query("group=='all'")[
            [
                "model",
                "quarter",
                "raw",
                "oof",
                "oof_mean",
                "oof_gain",
                "shape_var",
                "disagree",
                "accuracy",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    print(effect.query("metric=='oof'").round(6).to_string(index=False))
    print(deltas.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
