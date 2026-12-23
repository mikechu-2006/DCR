"""Compare 300k M soft and hard labels on full train and held-out validation.

The primary validation metric is the mean of separately cross-fitted single
model NLLs. The 3 x 100k ensemble comparison is descriptive only: the short
plans pool three seeds, whereas each long run follows its own seed's plan.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_archive as archive  # noqa: E402
from scripts import cnn_sv35_oracle_compare as comp  # noqa: E402
from scripts import cnn_sv35_oracle_full as full  # noqa: E402
from scripts import cnn_sv35_oracle_train as run  # noqa: E402
from scripts.cnn_sv35_oracle_verify import student_exposure  # noqa: E402

ctrl, job, SEEDS = comp.ctrl, run.job, comp.SEEDS
OUT = run.ROOT / "summary_full"
MODELS = ("bt_full", "soft_full", "soft_warm")
METRICS = ("raw", "oof", "oof_mean", "score_avg_refit")


def check_plan(ctx, cfg, tail, base):
    """Compare original batches before substituting Oracle probabilities."""
    seed = ctx[-1]["seed"]
    (k, warm_count), (n, total_count) = job.base.schedules()[seed]
    plan = ctx[3]
    if (
        len(plan) != n
        or base["views"] != total_count
        or base["steps"] != n
        or cfg["total_pairs"] != total_count
        or cfg["total_steps"] != n
        or cfg["steps"] != n - k
        or cfg["pairs"] != total_count - warm_count
        or cfg["teacher"] is None
        or cfg["objective"] != "soft"
        or cfg["stage"] != "full"
        or cfg["seed"] != seed
        or cfg["schedule"] != base["schedule_sha256"]
        or cfg["plan"] != job.train.plan_digest(tail)
        or job.train.plan_digest(plan[:k] + tail) != base["schedule_sha256"]
    ):
        raise ValueError(f"Unmatched 300k plan at seed {seed}")
    return plan[:k]


def read_seed(seed, cv, data, key):
    ctx = job.base.prepare(seed)
    ref_model, spec, val_sha = archive.load(ctx, seed)
    source = archive.ROOT / str(seed)
    folder = run.ROOT / str(seed) / "soft"
    model = job.base.initialize(ctx, "M", "warm")[0]
    cfg, tail = full.params(ctx, model, folder, key)
    warm = check_plan(ctx, cfg, tail, spec["config"])
    if (
        not job.check(source, spec)
        or not job.check(folder / "full", cfg)
        or cfg["teacher"] != key
        or cfg["warm_sha256"] != ctrl.digest(folder / "warm" / "final.pt")
    ):
        raise ValueError(f"Mismatched M endpoint at seed {seed}")
    result = {}
    for name, path, network, plan in (
        ("bt_full", source, ref_model, ctx[3]),
        ("soft_warm", folder / "warm", model, warm),
        ("soft_full", folder / "full", model, ctx[3]),
    ):
        x, v, meta = comp.read_endpoint(ctx[0], cv, data, path)
        if name == "soft_full":
            cp = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
            if cp["config"] != cfg or "final.pt" not in meta["files"]:
                raise ValueError("Mismatched full checkpoint")
            network.load_state_dict(cp["model"])
        if (name == "bt_full" and val_sha != meta["files"]["val_scores.csv"]) or (
            job.rf.old.state_digest(network) != meta["state"]
        ):
            raise ValueError(f"Inconsistent predictions {path}")
        meta.update(steps=len(plan), pairs=sum(len(item[1]) for item in plan))
        result[name] = x, v, meta, student_exposure(data, x, plan)
    return result


def compare_scores(cv, values, details):
    """Paired uncertainty for the matched 300k comparison only."""
    effects = ctrl.contrasts(cv, values, MODELS[:2], [("soft_full", "bt_full")])
    effects = effects[effects.metric.isin(METRICS)].copy()
    by_model = details.set_index(["model", "seed"]).sort_index()
    a, b = by_model.loc["soft_full"], by_model.loc["bt_full"]
    for row in (a, b):
        np.testing.assert_array_equal(row.index, SEEDS)
    for key in ("pairs", "steps"):
        np.testing.assert_array_equal(a[key], b[key])
    diff = (
        a[["train", "sampled", "raw", "oof", "mse", "raw_gap"]]
        - b[["train", "sampled", "raw", "oof", "mse", "raw_gap"]]
    )
    for metric in ("oof", "raw"):
        np.testing.assert_allclose(
            effects.loc[effects.metric == metric, "delta"],
            diff[metric].mean(),
            atol=1e-12,
            rtol=0,
        )
    return effects, diff.reset_index()


def summarize(cv, data, scores, inputs):
    if cv.val.split != "val":
        raise ValueError("Expected validation comparisons")
    details, summary, exposure, values = [], [], [], {}
    for name in MODELS:
        rows = []
        train = np.stack([scores[name, s][0] for s in SEEDS])
        val = np.stack([scores[name, s][1] for s in SEEDS])
        metrics, _ = ctrl.budget.val_row(cv, val)
        metrics["refit_gain"] = metrics["oof"] - metrics["score_avg_refit"]
        values[name] = metrics
        for seed in SEEDS:
            _, _, meta, seen = scores[name, seed]
            stats, bins = comp.fit_metrics(data.full, inputs, train[seed])
            np.testing.assert_allclose(
                stats["train"], seen["all_train"], atol=1e-11, rtol=0
            )
            raw = comp.avg(metrics[f"raw_{seed}"], cv.val.weight)
            rows.append(
                dict(
                    model=name,
                    seed=seed,
                    pairs=meta["pairs"],
                    steps=meta["steps"],
                    **stats,
                    **seen,
                    raw=raw,
                    raw_gap=raw - stats["train"],
                    oof=comp.avg(metrics[f"oof_{seed}"], cv.val.weight),
                )
            )
            exposure.extend(dict(model=name, seed=seed, **item) for item in bins)
        details.extend(rows)
        members = pd.DataFrame(rows)
        summary.append(
            dict(
                model=name,
                **members[["train", "sampled", "mse", "raw", "oof", "raw_gap"]]
                .mean()
                .to_dict(),
                **{
                    f"{key}_sd": members[key].std(ddof=1)
                    for key in ("train", "oof", "raw")
                },
                train_mean=data.full.loss_gradient(train.mean(0))[0],
                **{
                    key: comp.avg(metrics[key], cv.val.weight)
                    for key in (
                        "oof_mean",
                        "score_avg_refit",
                        "oof_gain",
                        "raw_mean",
                        "shape_var",
                    )
                },
            )
        )
    details, summary = pd.DataFrame(details), pd.DataFrame(summary)
    effects, deltas = compare_scores(cv, values, details)
    # This reference averages logits after separate cross-fitting on val,
    # and raw scores (beta=1) on train. No fitted model uses the other seeds.
    short = summary.set_index("model").loc["soft_warm"]
    split = details.loc[
        details.model != "soft_warm",
        ["model", "seed", "pairs", "steps", "train", "oof"],
    ].copy()
    ref = details[details.model == "soft_warm"]
    split["ensemble_pairs"] = ref.pairs.sum()
    split["ensemble_steps"] = ref.steps.sum()
    split["ensemble_train"] = short.train_mean
    split["ensemble_oof"] = short.oof_mean
    split["single_minus_ensemble_train"] = split.train - short.train_mean
    split["single_minus_ensemble_oof"] = split.oof - short.oof_mean
    return dict(
        summary=summary,
        details=details,
        contrasts=effects,
        seed_deltas=deltas,
        exposure=pd.DataFrame(exposure),
        descriptive_split=split,
    )


def analyze():
    cv = ctrl.CalibrationCV()
    data = ctrl.coverage.TrainingSet(job.p4.load_records("train"))
    inputs, teacher = comp.read_teacher(data)
    coverage = job.p4.manifest()["coverage"]
    if (
        cv.val.split != "val"
        or len(cv.val.y) != coverage["val"]["pairs"]
        or len(cv.val.ids) != coverage["val"]["charts"]
        or len(data.full.y) != coverage["train"]["pairs"]
        or len(data.all_charts) != coverage["train"]["charts"]
    ):
        raise ValueError("Incomplete SV35 splits")
    scores = {}
    for seed in SEEDS:
        for key, row in read_seed(seed, cv, data, teacher["sha256"]).items():
            scores[key, seed] = row
    tables = summarize(cv, data, scores, inputs)
    metadata = dict(
        protocol=job.p4.PROTOCOL,
        teacher=teacher,
        script=ctrl.digest(__file__),
        seeds=list(SEEDS),
        inputs={f"{name}/{s}": row[2] for (name, s), row in scores.items()},
        train_pairs=len(data.full.y),
        val_pairs=len(cv.val.y),
        held_out="val",
        primary="oof",
        paired_delta="soft_full - bt_full",
        bootstrap="paired accounts, fixed cross-fitted scales and trained models",
        descriptive_split="3 x 100k Soft includes different training samples",
        fold_seed=cv.fold_seed,
        draws=comp.study.DRAWS,
    )
    return tables, metadata


def main():
    tables, metadata = analyze()
    OUT.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        if not np.isfinite(frame.select_dtypes("number").to_numpy()).all():
            raise ValueError(f"Nonfinite metrics in {name}")
        job.train.save_file(
            OUT / (name + ".csv"), lambda p: frame.to_csv(p, index=False)
        )
    job.train.dump(OUT / "metadata.json", metadata)
    for name in ("summary", "contrasts", "seed_deltas", "descriptive_split"):
        print(tables[name].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
