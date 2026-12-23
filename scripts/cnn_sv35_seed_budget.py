"""SV35 H60 finite-budget checks, fixed training objective and validation-only cross-fitting."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_train as job, cnn_sv35_seed_coverage as coverage  # noqa: E402
from scripts.cnn_sv35_calibration import CalibrationCV, study  # noqa: E402

SEEDS = (0, 1, 2)
OUT = job.ROOT / "budget"
BETAS = ("raw", "oof")


def avg(x, w):
    return float(np.average(x, weights=w))


def normalized(x, w):
    rms = np.sqrt(np.average(x**2, weights=w, axis=1))
    if np.min(rms) <= 0:
        raise ValueError("Flat score difference")
    return x / rms[:, None]


def path_effect(pair, raw, target):
    """Move the scores towards the raw ensemble. All scores use beta=1."""
    z = raw[pair.b] - raw[pair.a]
    dz = (target[pair.b] - target[pair.a]) - z

    def evaluate(x):
        return avg(np.logaddexp(0, x) - pair.y * x, pair.weight)

    own = evaluate(z)
    end = evaluate(z + dz)
    slope = avg((expit(z) - pair.y) * dz, pair.weight)
    if not slope <= end - own + 1e-10:
        raise ValueError("Broken convexity check")
    return dict(nll=own, mean_nll=end, mean_minus_model=end - own, derivative=slope)


def read_all(cv, data, stages, ext, arms):
    val, training, trace, log = {}, {}, {}, {}
    for s in SEEDS:
        ctx = job.base.prepare(s)
        model, _, source = job.load_start(ctx, "cpu")
        for arm in arms:
            folder = job.ROOT / str(s) / arm
            row = job.read(folder / "result.json")
            cfg = row["config"]
            if (
                not job.check(folder, cfg)
                or cfg["arm"] != arm
                or cfg["script"] != job.train.digest(job.__file__)
                or any(cfg[k] != v for k, v in source.items())
                or "3090" not in row["runtime"]["gpu"]
            ):
                raise ValueError(f"Unverified run {folder}")
            base = job.base.OUTPUT / str(s) / "H60"
            if arm == "baseline":
                if (
                    cfg["steps"]
                    or row["state"] != source["start"]
                    or row["files"]["val_scores.csv"]
                    != job.train.digest(base / "val_scores.csv")
                ):
                    raise ValueError(f"Wrong replay {s}")
            else:
                if (
                    cfg["sha"] != ext[s][arm]
                    or cfg["steps"] != source["origin_steps"]
                    or cfg["additional"]
                    != len(stages["fresh" if arm == "fresh" else "joint"][s].train.y)
                ):
                    raise ValueError(f"Wrong draws {folder}")
                cp = torch.load(
                    folder / "final.pt", map_location="cpu", weights_only=True
                )
                model.load_state_dict(cp["model"])
                if (
                    cp["config"] != cfg
                    or job.rf.old.state_digest(model) != row["state"]
                ):
                    raise ValueError(f"Wrong checkpoint {folder}")
            raw = cv.read_scores(folder / "val_scores.csv")
            table = pd.read_csv(
                folder / "train_scores.csv", float_precision="round_trip"
            ).set_index("beatmap_id", verify_integrity=True)
            np.testing.assert_array_equal(np.sort(table.index), data.all_charts)
            np.testing.assert_array_equal(
                table.n_frames, [ctx[0].frames[i] for i in table.index]
            )
            if not np.isfinite(table.score).all():
                raise ValueError("Nonfinite training score")
            training[arm, s] = table.loc[data.chart_ids, "score"].to_numpy()
            val[arm, s] = raw
            for i, step in enumerate(cfg["intermediate"], 1):
                trace[arm, i, s] = cv.read_scores(folder / f"step{step}/val_scores.csv")
            log[f"{s}_{arm}"] = dict(
                result=job.train.digest(folder / "result.json"), config=cfg
            )
    return val, training, trace, log


def val_row(cv, scores):
    ds = cv.val
    w = ds.weight
    y = ds.y
    x = scores[:, ds.ib] - scores[:, ds.ia]
    zn = normalized(x, w)
    oof = [cv.crossfit(v, include_length=False) for v in scores]
    z = x * np.stack([d["global_beta"] for d in oof])
    order = np.sign(x)
    shape = zn - zn.mean(axis=0)
    raw = x - x.mean(axis=0)

    def bce(logits):
        return np.logaddexp(0, logits) - y * logits

    values = dict(
        shape_var=(shape**2).mean(0),
        raw_var=(raw**2).mean(0),
        disagree=np.ptp(order, axis=0) > 0,
        accuracy=(((order + 1) / 2) == y).mean(0),
        score_avg_refit=cv.crossfit(scores.mean(0), include_length=False)[
            "global_loss"
        ],
    )
    for tag, logits in zip(BETAS, (x, z)):
        loss = bce(logits)
        values[tag] = loss.mean(0)
        values[tag + "_mean"] = bce(logits.mean(0))
        values[tag + "_gain"] = values[tag] - values[tag + "_mean"]
        for s in SEEDS:
            values[tag + "_" + str(s)] = loss[s]
    return values, shape


def train_rows(training, arms, data, stages):
    rows = []
    for arm in arms:
        target = np.mean([training[arm, s] for s in SEEDS], axis=0)
        for s in SEEDS:
            raw = training[arm, s]
            for group, ds in [("full", data.full)] + [
                (q, stages[q][s].train) for q in coverage.STAGES
            ]:
                rows.append(
                    dict(
                        model=arm, seed=s, sample=group, **path_effect(ds, raw, target)
                    )
                )
    return pd.DataFrame(rows)


def time_vs_seeds(z, y, weight):
    """Use exactly the same nine members, changing only their grouping."""
    if z.shape != (3, 3, len(y)):
        raise ValueError("Expected time x seed x comparison")

    def nll(logits):
        return np.average(np.logaddexp(0, logits) - y * logits, weights=weight, axis=-1)

    single = float(nll(z).mean())
    over_seeds = float(nll(z.mean(axis=1)).mean())
    over_time = float(nll(z.mean(axis=0)).mean())
    return dict(
        single=single,
        across_seeds=over_seeds,
        across_time=over_time,
        seed_gain=single - over_seeds,
        time_gain=single - over_time,
        last_single=float(nll(z[-1]).mean()),
        last_ensemble=float(nll(z[-1].mean(axis=0))),
    )


def late_checkpoints(cv, val, trace, arm):
    ds = cv.val
    late = np.stack(
        [[trace[arm, i, s] if i < 4 else val[arm, s] for s in SEEDS] for i in (2, 3, 4)]
    )
    raw = late[:, :, ds.ib] - late[:, :, ds.ia]
    beta = np.stack(
        [
            [cv.crossfit(x, include_length=False)["global_beta"] for x in checkpoint]
            for checkpoint in late
        ]
    )
    return {
        key: time_vs_seeds(z, ds.y, ds.weight)
        for key, z in (("raw", raw), ("oof", raw * beta))
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    arms = ["baseline"] if args.baseline else ["baseline", "fresh", "replay"]
    OUT.mkdir(exist_ok=True, parents=True)
    cv = CalibrationCV()
    data = coverage.TrainingSet(job.p4.load_records("train"))
    stages, ext = coverage.reconstruct(data)
    val, training, trace, log = read_all(cv, data, stages, ext, arms)
    train_table = train_rows(training, arms, data, stages)
    train_table.to_csv(OUT / "train.csv", index=False)
    print(
        train_table.groupby(["model", "sample"])[
            ["nll", "mean_nll", "mean_minus_model", "derivative"]
        ]
        .mean()
        .round(6),
        flush=True,
    )
    ds = cv.val
    summaries = []
    values = {}
    for a in arms:
        for i in (0,) if a == "baseline" else (1, 2, 3, 4):
            scores = np.stack(
                [trace[a, i, s] if i in (1, 2, 3) else val[a, s] for s in SEEDS]
            )
            metrics, shape = val_row(cv, scores)
            if a == "baseline":
                original = shape
            delta = shape - original
            metrics["shift"] = (delta**2).mean(0)
            metrics["remaining"] = (shape * original).mean(0)
            for group in ("all", "both_long", "zero", "LL"):
                m = cv.masks[group]
                summary = {k: avg(v[m], ds.weight[m]) for k, v in metrics.items()}
                summaries.append(dict(model=a, quarter=i, group=group, **summary))
            if i in (0, 4):
                values[a] = metrics
    table = pd.DataFrame(summaries)
    table.to_csv(OUT / "validation.csv", index=False)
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
    report = dict(inputs=log)
    if not args.baseline:
        report["late"] = {
            a: late_checkpoints(cv, val, trace, a) for a in ("fresh", "replay")
        }
        pairs = [("fresh", "baseline"), ("replay", "baseline"), ("fresh", "replay")]
        for k in ("oof", "oof_gain", "shape_var", "accuracy", "disagree", "oof_mean"):
            vs = {a: values[a][k].astype(float) for a in arms}
            report[k] = dict(
                ci=study.account_intervals(
                    ds.account, ds.weight, vs, pairs, study.DRAWS
                ),
                leave=study.leave_family(
                    cv.family[ds.ia], cv.family[ds.ib], ds.weight, vs, pairs
                ),
                delta={a + "-" + b: avg(vs[a] - vs[b], ds.weight) for a, b in pairs},
            )
    job.train.dump(OUT / "report.json", report)


if __name__ == "__main__":
    main()
