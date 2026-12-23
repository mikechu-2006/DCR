"""Paired H60 minibatch contrasts on the SV35 training and validation partitions.

Run --arms large, --arms large scaled, or omit --arms for all three interventions.
The latter writes seeds/batch_summary/, partial runs use a named subdirectory.
When present, double supplies the small-batch 2x LR cell of the factorial design.
"""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_batch as batch, cnn_sv35_seed_lr_summary as ctrl  # noqa: E402

job, budget, coverage, study = batch.job, ctrl.budget, ctrl.coverage, ctrl.study
SEEDS, digest = ctrl.SEEDS, ctrl.digest
OUT = job.ROOT / "batch_summary"
DESIGN = {"large": (4, 1.0), "scaled": (4, 2.0), "balanced": (1, 1.0)}


def select(requested, double="auto"):
    if (
        not requested
        or len(set(requested)) != len(requested)
        or not set(requested) <= DESIGN.keys()
    ):
        raise ValueError("Choose distinct minibatch arms")
    chosen = tuple(k for k in DESIGN if k in requested)
    eligible = {"large", "scaled"} <= set(chosen)
    if double == "required" and not eligible:
        raise ValueError("The interaction requires both large and scaled")
    ready = all((ctrl.folder("double", s) / "result.json").is_file() for s in SEEDS)
    include = double == "required" or double == "auto" and eligible and ready
    refs = ("baseline", "double") if include else ("baseline",)
    return chosen, refs


def effects(arms):
    """Return signed linear contrasts, applying each to the matched seeds."""
    terms = {a + "-baseline": {a: 1, "baseline": -1} for a in arms if a != "baseline"}
    if {"large", "scaled"} <= set(arms):
        terms["scaled-large"] = {"scaled": 1, "large": -1}
        if "double" in arms:
            terms["scaled-double"] = {"scaled": 1, "double": -1}
            terms["interaction"] = {
                "scaled": 1,
                "large": -1,
                "double": -1,
                "baseline": 1,
            }
    return terms


def read_clip(path, n):
    """Optional sidecar. A partial restart may have no complete per-step summary."""
    if not path.is_file():
        return dict(complete=False, observed=0)
    info = job.read(path)
    count, k = info["steps"], info["clipped"]
    if not (
        type(count) is int
        and type(k) is int
        and 0 <= k <= count <= n
        and 0 <= info["median"] <= info["p90"] < math.inf
    ):
        raise ValueError(f"Invalid clipping summary {path}")
    if count < n:
        return dict(complete=False, observed=count)
    return dict(
        complete=True,
        observed=count,
        clipped=k,
        clip_rate=k / count,
        median=info["median"],
        p90=info["p90"],
    )


def pooled_clipping(frame):
    result = {}
    for a, g in frame.groupby("model"):
        if set(g.seed) != set(SEEDS) or len(g) != len(SEEDS):
            raise ValueError("Every arm needs the same three seeds")
        ok = bool(g.complete.all())
        result[a] = dict(
            complete=ok,
            clip_rate=float(g.clipped.sum() / g.observed.sum()) if ok else None,
        )
    return result


def sampled_objective(packed, chart_ids):
    """Average each optimizer step equally, including a possible short last step."""
    fields = []
    for group in packed:
        for ids, i, j, y, w in group:
            pos = np.searchsorted(chart_ids, ids)
            if not np.array_equal(chart_ids[pos], ids):
                raise ValueError("Unknown train chart")
            fields.append((pos[i], pos[j], y, w.astype(float) / len(group)))
    pair = coverage.Comparisons(*(np.concatenate(v) for v in zip(*fields, strict=True)))
    np.testing.assert_allclose(pair.weight.sum(), len(packed), rtol=1e-7)
    return pair


def check_plan(arm, seed, plan, cfg, old, warm_digest, original_hash):
    accum, scale = DESIGN[arm]
    flat = [item for group in plan for item in group]
    start, end = job.base.schedules()[seed]
    count = end[0] - start[0]
    sizes = [min(accum, count - i) for i in range(0, count, accum)]
    if [len(g) for g in plan] != sizes:
        raise ValueError("Wrong optimizer group sizes")
    sha = job.train.plan_digest(flat)
    comparisons = sum(len(item[1]) for item in flat)
    if arm == "balanced":
        expected = batch.sampling.balanced_plan(
            job.p4.load_records("train"), seed, count
        )
        if sha != job.train.plan_digest(expected) or sha == original_hash:
            raise ValueError("Unexpected balanced sample")
    elif sha != original_hash or comparisons != end[1] - start[1]:
        raise ValueError("Unexpected original joint sample")
    expected = dict(
        arm=arm,
        seed=seed,
        start=warm_digest,
        warm=old["warm_sha256"],
        source=old["schedule_sha256"],
        steps=len(sizes),
        script=digest(batch.__file__),
        trainer=digest(job.__file__),
        sampler=digest(batch.sampling.__file__),
        sha=sha,
        comparisons=comparisons,
        microbatches=count,
        accumulation=accum,
        lr_scale=scale,
    )
    ctrl.match_config(cfg, expected)


def check_weights(path, row, model, cfg):
    """Check endpoint config, state, and optional optimizer before reading scores."""
    saved = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    if (
        saved["config"] != cfg
        or job.rf.old.state_digest(model) != row["state"]
        or model.od_slope.item() != row["od_slope"]
        or model.local.conv1.weight[:, 12:].count_nonzero()
    ):
        raise ValueError(f"Wrong final state at {path}")
    latest = path / "latest.pt"
    if not latest.exists():
        return None
    cp = torch.load(latest, map_location="cpu", weights_only=True)
    model.load_state_dict(cp["model"])
    n = cfg["steps"]
    opt = cp["optimizer"]
    mult = cfg["lr_scale"] * batch.multiplier(n - 1, n)
    if (
        cp["config"] != cfg
        or cp["step"] != n
        or job.rf.old.state_digest(model) != row["state"]
        or {int(v["step"].item()) for v in opt["state"].values()} != {n}
        or not all(
            math.isclose(g["lr"], g["base_lr"] * mult) for g in opt["param_groups"]
        )
    ):
        raise ValueError(f"Optimizer mismatch at {path}")
    return digest(latest)


def inputs(cv, data, stages, ext, chosen, refs):
    if cv.val.split != "val":
        raise ValueError("Expected validation comparisons only")
    val, train, logs, _ = ctrl.read_inputs(cv, data, stages, ext, refs)
    samples = {}
    schedule = []
    for s in SEEDS:
        ctx = job.base.prepare(s)
        warm_model, orig = job.base.initialize(ctx, "H60", "joint")
        warm_digest = job.rf.old.state_digest(warm_model)
        for a in refs:
            samples[a, s] = stages["joint"][s].train
            if a == "double" and logs[f"{s}_double"]["config"]["start"] != warm_digest:
                raise ValueError("Different warm model for double")
        for a in chosen:
            path = batch.ROOT / str(s) / a
            model, packed, cfg = batch.setup(ctx, a)
            check_plan(a, s, packed, cfg, orig, warm_digest, ext[s]["replay"])
            mid = round(cfg["steps"] / 2)
            row = job.read(path / "result.json")
            if set(row["files"]) != ctrl.manifest_files(a, [mid]) or not job.check(
                path, cfg
            ):
                raise ValueError(f"Incomplete artifacts at {path}")
            latest = check_weights(path, row, model, cfg)
            sub = path / f"step{mid}"
            val[a, 2, s] = ctrl.validate_val(cv, sub, job.read(sub / "metrics.json"))
            val[a, 4, s] = ctrl.validate_val(cv, path, row)
            df = pd.read_csv(
                path / "train_scores.csv", float_precision="round_trip"
            ).set_index("beatmap_id", verify_integrity=True)
            np.testing.assert_array_equal(np.sort(df.index), data.all_charts)
            np.testing.assert_array_equal(
                df.n_frames, [ctx[0].frames[i] for i in df.index]
            )
            if not np.isfinite(df.score).all():
                raise ValueError(f"Nonfinite scores at {path}")
            train[a, s] = df.loc[data.chart_ids, "score"].to_numpy()
            samples[a, s] = sampled_objective(packed, data.chart_ids)
            clip = path / "clip.json"
            schedule.append(
                dict(
                    model=a,
                    seed=s,
                    updates=cfg["steps"],
                    microbatches=cfg["microbatches"],
                    last_group=len(packed[-1]),
                    comparisons=cfg["comparisons"],
                    lr_scale=cfg["lr_scale"],
                    **read_clip(clip, cfg["steps"]),
                )
            )
            logs[f"{s}_{a}"] = dict(
                result=digest(path / "result.json"),
                files=row["files"],
                state=row["state"],
                runtime=row["runtime"],
                config=cfg,
                optimizer_end_sha=latest,
                clip_sha=digest(clip) if clip.exists() else None,
            )
    return val, train, samples, logs, pd.DataFrame(schedule)


def training_rows(arms, training, samples, data, stages):
    rows = []
    for a in arms:
        target = np.mean([training[a, s] for s in SEEDS], axis=0)
        for s in SEEDS:
            for name, ds in (
                ("full", data.full),
                ("joint", stages["joint"][s].train),
                ("own", samples[a, s]),
            ):
                row = budget.path_effect(ds, training[a, s], target)
                rows.append(dict(model=a, seed=s, sample=name, **row))
    return pd.DataFrame(rows)


def masks(cv):
    ds = cv.val
    groups = {
        k: cv.masks[k]
        for k in ("all", *study.CELLS, "any_short", "both_long", "zero", "exposed")
    }
    groups["both_long_zero"] = groups["both_long"] & groups["zero"]
    notes = job.p4.chart_table().loc[ds.ids].notes.to_numpy()
    dense = notes * 100 > 15 * cv.frames
    groups["both_dense"] = dense[ds.ia] & dense[ds.ib]
    groups["neither_dense"] = ~(dense[ds.ia] | dense[ds.ib])
    return groups


def validation(cv, arms, val, groups):
    ds = cv.val
    if ds.split != "val":
        raise ValueError("Validation only")
    rows = []
    endpoints = {}
    for a in arms:
        quarters = (
            (4,) if a == "baseline" else (1, 2, 3, 4) if a == "double" else (2, 4)
        )
        for q in quarters:
            scores = np.stack([val[a, q, s] for s in SEEDS])
            values, shape = budget.val_row(cv, scores)
            values["refit_gain"] = values["oof"] - values["score_avg_refit"]
            for s in SEEDS:
                values[f"shape_contrib_{s}"] = shape[s] ** 2
                values[f"accuracy_{s}"] = (
                    np.sign(scores[s, ds.ib] - scores[s, ds.ia]) + 1
                ) / 2 == ds.y
            if q == 4:
                endpoints[a] = values
            for label, m in groups.items():
                w = ds.weight[m]
                rows.append(
                    dict(
                        model=a,
                        quarter=q,
                        group=label,
                        pairs=int(m.sum()),
                        mass=w.sum() / ds.weight.sum(),
                        **{k: budget.avg(v[m], w) for k, v in values.items()},
                    )
                )
    return pd.DataFrame(rows), endpoints


def contrasts(cv, values, arms, groups):
    """Paired account intervals and leave-one-family ranges for every endpoint contrast."""
    ds = cv.val
    terms = effects(arms)
    rows = []
    for group, m in groups.items():
        w = ds.weight[m]
        vectors = {"zero": np.zeros(len(w))}
        for contrast, weights in terms.items():
            for metric in ctrl.METRICS:
                vectors[contrast + "_" + metric] = sum(
                    v * values[a][metric][m].astype(float) for a, v in weights.items()
                )
        pairs = [(name, "zero") for name in vectors if name != "zero"]
        ci = study.account_intervals(ds.account[m], w, vectors, pairs, study.DRAWS)
        loo = study.leave_family(
            cv.family[ds.ia[m]], cv.family[ds.ib[m]], w, vectors, pairs
        )
        for contrast in terms:
            for metric in ctrl.METRICS:
                name = contrast + "_" + metric
                key = name + "-zero"
                lo, hi = ci[key]
                rows.append(
                    dict(
                        group=group,
                        comparison=contrast,
                        metric=metric,
                        delta=budget.avg(vectors[name], w),
                        account_lo=lo,
                        account_hi=hi,
                        **loo.get(key, {}),
                    )
                )
    return pd.DataFrame(rows)


def seed_deltas(arms, train, val):
    table = val.query("group=='all' and quarter==4").set_index("model")
    training = train.set_index(["model", "sample", "seed"])
    rows = []
    for name, weights in effects(arms).items():
        for s in SEEDS:
            row = {
                k: sum(v * table.loc[a, f"{k}_{s}"] for a, v in weights.items())
                for k in ("oof", "raw", "accuracy", "shape_contrib")
            }
            for k in ("full", "joint", "own"):
                row["train_" + k] = sum(
                    v * training.loc[(a, k, s), "nll"] for a, v in weights.items()
                )
            rows.append(dict(comparison=name, seed=s, **row))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arms", "--arm", nargs="+", choices=tuple(DESIGN), default=list(DESIGN)
    )
    parser.add_argument(
        "--double", choices=("auto", "required", "skip"), default="auto"
    )
    args = parser.parse_args()
    chosen, refs = select(args.arms, args.double)
    paths = [ctrl.folder(a, s) for a in refs for s in SEEDS] + [
        batch.ROOT / str(s) / a for a in chosen for s in SEEDS
    ]
    missing = [str(path) for path in paths if not (path / "result.json").is_file()]
    if missing:
        raise FileNotFoundError("Missing endpoints: " + ", ".join(missing))
    arms = refs + chosen
    out = OUT if len(chosen) == len(DESIGN) else OUT / "_".join(chosen)
    cv = ctrl.CalibrationCV()
    data = coverage.TrainingSet(job.p4.load_records("train"))
    stages, ext = coverage.reconstruct(data)
    val, train, samples, logs, info = inputs(cv, data, stages, ext, chosen, refs)
    clip = pooled_clipping(info)
    train_table = training_rows(arms, train, samples, data, stages)
    groups = masks(cv)
    val_table, values = validation(cv, arms, val, groups)
    effect = contrasts(cv, values, arms, groups)
    deltas = seed_deltas(arms, train_table, val_table)
    for v, k in (
        ("shape_var", "shape_contrib"),
        ("raw", "raw"),
        ("oof", "oof"),
        ("accuracy", "accuracy"),
    ):
        point = (
            effect[(effect.metric == v) & (effect.group == "all")]
            .set_index("comparison")
            .delta
        )
        np.testing.assert_allclose(
            point.sort_index(),
            deltas.groupby("comparison")[k].mean().sort_index(),
            atol=1e-12,
        )
    out.mkdir(exist_ok=True, parents=True)
    for name, df in (
        ("validation", val_table),
        ("train", train_table),
        ("contrasts", effect),
        ("seed_deltas", deltas),
        ("updates", info),
    ):
        df.to_csv(out / (name + ".csv"), index=False)
    job.train.dump(
        out / "report.json",
        dict(
            inputs=logs,
            arms=arms,
            comparisons=effects(arms),
            clipping=clip,
            train_pairs=len(data.full.y),
            val_pairs=len(cv.val.y),
            bootstrap=study.DRAWS,
            fold_seed=cv.fold_seed,
        ),
    )
    print("Results", out)
    print(info.to_string(index=False))
    print(
        train_table.pivot_table(values="nll", index="model", columns="sample").round(6)
    )
    print(
        val_table.query("group=='all'")[
            [
                "model",
                "quarter",
                "oof",
                "oof_mean",
                "oof_gain",
                "score_avg_refit",
                "shape_var",
                "disagree",
                "accuracy",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    print(
        effect.query("group=='all' and metric=='oof'").round(6).to_string(index=False)
    )
    print(deltas.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
