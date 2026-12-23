"""Verify H60 scheduler controls and evaluate held-out validation chart families.

Run scripts/cnn_sv35_seed_scheduler_summary.py after all nine endpoints exist.
Only holdout is primary. full_monitor_used includes scheduler inputs and is
included for descriptive compatibility only. No training job is submitted here.
"""

import copy
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_calibration as cal, cnn_sv35_seed_budget as budget  # noqa: E402
from scripts import cnn_sv35_seed_lr_summary as ctrl  # noqa: E402
from scripts import cnn_sv35_seed_scheduler as run  # noqa: E402

job, study, SEEDS = budget.job, cal.study, budget.SEEDS
OUT = job.ROOT / "scheduler_summary"
ARMS = ("cosine", "delayed", "plateau")
PAIRS = (("delayed", "cosine"), ("plateau", "cosine"), ("plateau", "delayed"))
PARTS = ("holdout", "full_monitor_used")
digest = job.train.digest


def check_regions(cv, masks):
    """Verify a complete family split. Preserve weights computed on all opponents."""
    ds = cv.val
    if ds.split != "val":
        raise ValueError("Validation observations only")
    monitor = cal.assign_folds(cv.family, cal.SEED, n=3) == 0
    a, b = monitor[ds.ia], monitor[ds.ib]
    expected = (monitor, a & b, ~(a | b))
    if len(masks) != 3 or any(
        v.dtype != np.bool_ or not np.array_equal(v, q)
        for v, q in zip(masks, expected, strict=True)
    ):
        raise ValueError("Wrong scheduler split or a crossing pair was included")
    return expected


def holdout_cv(cv, masks):
    """Remove monitored endpoints, remap indices and build *new* internal folds."""
    monitor, _, keep = check_regions(cv, masks)
    old = cv.val
    chart = ~monitor
    ds = copy.copy(old)
    ds.ids = np.asarray(old.ids)[chart].tolist()
    ds.pos = {bid: i for i, bid in enumerate(ds.ids)}
    ds.rows = old.rows.loc[old.rows.beatmap_id.isin(ds.ids)].copy()
    new_id = np.full(len(old.ids), -1)
    new_id[chart] = np.arange(chart.sum())
    ds.ia, ds.ib = new_id[old.ia[keep]], new_id[old.ib[keep]]
    if np.any(ds.ia < 0) or np.any(ds.ib < 0):
        raise ValueError("Scheduler chart in held-out comparison")
    ds.weight, ds.y = old.weight[keep], old.y[keep]
    _, ds.account = np.unique(old.account[keep], return_inverse=True)
    ds.coverage = dict(
        charts=len(ds.ids),
        pairs=len(ds.y),
        comparable_accounts=len(np.unique(ds.account)),
    )
    held = copy.copy(cv)
    held.val = ds
    held.family, held.frames = cv.family[chart], cv.frames[chart]
    held.masks = {k: m[keep] for k, m in cv.masks.items()}
    held.fold_seed = cal.SEED
    held.folds = {"family": list(cal.make_folds(ds, held.family, "family", cal.SEED))}
    if np.intersect1d(cv.family[monitor], held.family).size:
        raise ValueError("Leaked monitor family")
    hits = np.zeros(len(ds.y), int)
    for _, fit, ev in held.folds["family"]:
        train_ids = held.family[np.r_[ds.ia[fit], ds.ib[fit]]]
        eval_ids = held.family[np.r_[ds.ia[ev], ds.ib[ev]]]
        if not len(fit) or np.intersect1d(train_ids, eval_ids).size:
            raise ValueError("Invalid held-out calibration fold")
        np.add.at(hits, ev, 1)
    np.testing.assert_array_equal(hits, np.ones(len(hits), int))
    return held


def score(cv, model, raw, split):
    """Re-estimate all RMS scales and every beta within this comparison population."""
    ds = cv.val
    if (
        ds.split != "val"
        or split not in PARTS
        or raw.shape != (len(SEEDS), len(ds.ids))
    ):
        raise ValueError("Invalid score cohort")
    metrics, shape = budget.val_row(cv, raw)
    metrics["refit_gain"] = metrics["oof"] - metrics["score_avg_refit"]
    diff = raw[:, ds.ib] - raw[:, ds.ia]
    signs = (np.sign(diff) + 1) / 2
    for s in SEEDS:
        metrics[f"accuracy_{s}"] = signs[s] == ds.y
        metrics[f"shape_contrib_{s}"] = shape[s] ** 2
    row = dict(
        split=split,
        model=model,
        pairs=len(ds.y),
        weight=float(ds.weight.sum()),
        charts=len(ds.ids),
        accounts=len(np.unique(ds.account)),
    )
    row.update({k: budget.avg(v, ds.weight) for k, v in metrics.items()})
    return row, metrics


def comparisons(cv, values, split):
    """Paired intervals conditional on trained networks, calibration and chart pool."""
    ds = cv.val
    rows = []
    for key in ctrl.METRICS:
        by_arm = {a: values[a][key].astype(float) for a in ARMS}
        ci = study.account_intervals(ds.account, ds.weight, by_arm, PAIRS, study.DRAWS)
        leave = study.leave_family(
            cv.family[ds.ia], cv.family[ds.ib], ds.weight, by_arm, PAIRS
        )
        for a, b in PAIRS:
            name = a + "-" + b
            lo, hi = ci[name]
            rec = dict(
                split=split,
                comparison=name,
                metric=key,
                delta=budget.avg(by_arm[a] - by_arm[b], ds.weight),
                account_lo=lo,
                account_hi=hi,
                **leave.get(name, {}),
            )
            seed_key = "shape_contrib" if key == "shape_var" else key
            if seed_key + "_0" in values[a]:
                diffs = [
                    budget.avg(
                        values[a][f"{seed_key}_{s}"].astype(float)
                        - values[b][f"{seed_key}_{s}"].astype(float),
                        ds.weight,
                    )
                    for s in SEEDS
                ]
                np.testing.assert_allclose(np.mean(diffs), rec["delta"], atol=1e-12)
                rec.update({f"seed_{s}": d for s, d in enumerate(diffs)})
            rows.append(rec)
    return rows


def validation(cv, masks, val):
    held = holdout_cv(cv, masks)
    rows, effects = [], []
    for split, pop, charts in (
        (PARTS[0], held, ~masks[0]),
        (PARTS[1], cv, np.ones(len(cv.val.ids), bool)),
    ):
        values = {}
        for a in ARMS:
            raw = np.stack([val[a, s][charts] for s in SEEDS])
            row, values[a] = score(pop, a, raw, split)
            rows.append(row)
        effects.extend(comparisons(pop, values, split))
    return pd.DataFrame(rows), pd.DataFrame(effects)


def training(data, scores):
    rows = []
    for a in ARMS:
        target = np.mean([scores[a, s] for s in SEEDS], axis=0)
        for s in SEEDS:
            stats = budget.path_effect(data.full, scores[a, s], target)
            rows.append(dict(model=a, seed=s, pairs=len(data.full.y), **stats))
    return pd.DataFrame(rows)


def verify_trace(arm, n, trace):
    """Replay an independent one-based schedule including plateau patience and floor."""
    records = trace["records"]
    checks = [round(n * k / 20) for k in range(1, 21)]
    if arm not in ARMS or n < 20 or [r["step"] for r in records] != checks:
        raise ValueError("Missing or misaligned scheduler checkpoints")
    fields = ("rate", "next_rate", "raw", "nll", "beta")
    for row in records:
        if (
            not all(math.isfinite(row[k]) and row[k] > 0 for k in fields)
            or row["nll"] > row["raw"] + 1e-9
        ):
            raise ValueError("Invalid monitor observation")
    warm = checks[0]
    decay = checks[9] if arm == "delayed" else warm
    plateau, stale, best = 1.0, 0, math.inf
    history = {r["step"]: r for r in records}
    rates = []
    drops = []
    for step in range(1, n + 1):
        if step <= warm:
            rate = step / warm
        elif arm == "plateau":
            rate = plateau
        else:
            phase = max(0, step - decay) / (n - decay)
            rate = 0.55 + 0.45 * math.cos(math.pi * phase)
        rates.append(rate)
        if arm == "plateau" and step in history and step != n:
            x = history[step]["nll"]
            if x < best - 0.0003:
                best, stale = x, 0
            else:
                stale += 1
            if stale > 2:
                stale = 0
                reduced = max(plateau / 2, 0.1)
                if reduced < plateau:
                    drops.append(step)
                plateau = reduced
    rates = np.array(rates)
    i = np.array(checks)
    for field, expected in (
        ("rate", rates[i - 1]),
        ("next_rate", rates[np.minimum(i, n - 1)]),
    ):
        np.testing.assert_allclose(
            [r[field] for r in records], expected, rtol=1e-11, atol=1e-13
        )
    np.testing.assert_allclose(
        trace["mean_multiplier"], rates.mean(), rtol=1e-11, atol=1e-13
    )
    declines = np.flatnonzero(np.diff(rates) < -1e-12) + 2
    info = dict(
        steps=n,
        area=float(rates.sum()),
        mean_multiplier=float(rates.mean()),
        last_rate=float(rates[-1]),
        decay_updates=len(declines),
        first_lower_step=int(declines[0]) if len(declines) else None,
        plateau_reductions=len(drops),
        reduced_after_steps=",".join(map(str, drops)),
        reduced_after_pct=",".join(str(5 * (checks.index(k) + 1)) for k in drops),
    )
    return rates, info


def monitor_check(ds, raw, monitor_pairs, last):
    """The monitor runs on separately packed BF16 batches. Report final score drift."""
    a, b, y, w = (x[monitor_pairs] for x in (ds.ia, ds.ib, ds.y, ds.weight))
    beta = run.fit_beta(raw, a, b, y, w)
    x = raw[b] - raw[a]

    def nll(z):
        return budget.avg(np.logaddexp(0, z) - y * z, w)

    drift = {
        f"monitor_{k}_drift": v - last[k]
        for k, v in (("beta", beta), ("nll", nll(beta * x)), ("raw", nll(x)))
    }
    if (
        any(abs(drift[k]) > 1e-3 for k in ("monitor_nll_drift", "monitor_raw_drift"))
        or abs(drift["monitor_beta_drift"]) > 0.01
    ):
        raise ValueError(f"Check endpoint against monitor predictions {drift}")
    return drift


def verify_manifest(path, cfg):
    """An endpoint must contain exactly the files written by scheduler.run."""
    row = job.read(path / "result.json")
    expected = {"final.pt", "val_scores.csv", "train_scores.csv", "trace.json"}
    if set(row["files"]) != expected or not job.check(path, cfg):
        raise ValueError(f"Incomplete scheduler result at {path}")
    return row


def verify_weights(path, row, model, cfg, trace):
    saved = torch.load(path / "final.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(saved["model"])
    if (
        saved["config"] != cfg
        or job.rf.old.state_digest(model) != row["state"]
        or model.od_slope.item() != row["od_slope"]
        or model.local.conv1.weight[:, 12:].count_nonzero()
    ):
        raise ValueError(f"Invalid final checkpoint at {path}")
    checkpoint = path / "latest.pt"
    if checkpoint.exists():
        cp = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(cp["model"])
        groups = cp["optimizer"]["param_groups"]
        if (
            cp["config"] != cfg
            or cp["step"] != cfg["steps"]
            or cp["records"] != trace["records"]
            or not math.isclose(
                cp["area"] / cp["step"], trace["mean_multiplier"], rel_tol=1e-12
            )
            or job.rf.old.state_digest(model) != row["state"]
            or not all(
                math.isclose(g["lr"], g["base_lr"] * trace["records"][-1]["rate"])
                for g in groups
            )
            or {int(x["step"].item()) for x in cp["optimizer"]["state"].values()}
            != {cfg["steps"]}
        ):
            raise ValueError(f"Wrong optimizer checkpoint at {path}")
        return digest(checkpoint)
    return None


def check_setup(ctx, arm, model, plan, cfg, monitor):
    seed = ctx[-1]["seed"]
    warm, old = job.base.initialize(ctx, "H60", "joint")
    start, end = job.base.schedules()[seed]
    steps = end[0] - start[0]
    original = job.train.plan_digest(ctx[3][start[0] : end[0]])
    if (
        len(plan) != steps
        or job.train.plan_digest(plan) != original
        or sum(len(t[1]) for t in plan) != end[1] - start[1]
        or job.rf.old.state_digest(warm) != job.rf.old.state_digest(model)
        or old["field"] != 6001
        or old["sv"]
        or old["scale"] != 0.4
        or old["od_input"] != "head"
    ):
        raise ValueError("Training control differs from archived H60")
    expected = dict(
        arm=arm,
        seed=seed,
        steps=steps,
        comparisons=end[1] - start[1],
        sha=original,
        warm=old["warm_sha256"],
        start=job.rf.old.state_digest(warm),
        source=old["schedule_sha256"],
        script=digest(run.__file__),
        trainer=digest(job.__file__),
        options=dict(
            mode="min",
            factor=0.5,
            patience=2,
            threshold=0.0003,
            threshold_mode="abs",
            cooldown=0,
        ),
        checks=[round(steps * k / 20) for k in range(1, 21)],
        family_seed=cal.SEED,
        monitor_ids=np.asarray(ctx[1].ids)[monitor].tolist(),
        monitor_pairs=12736,
        holdout_pairs=54557,
    )
    if cfg != expected:
        raise ValueError(f"Scheduler settings mismatch {seed} {arm}")


def read_inputs(cv, masks, data):
    monitor, watch, _ = check_regions(cv, masks)
    val, train, logs = {}, {}, {}
    curves, checks, schedules = [], [], []
    for s in SEEDS:
        ctx = job.base.prepare(s)
        if ctx[1].ids != cv.val.ids:
            raise ValueError("Mismatched validation order")
        for a in ARMS:
            path = run.ROOT / str(s) / a
            model, plan, cfg = run.setup(ctx, a)
            check_setup(ctx, a, model, plan, cfg, monitor)
            row = verify_manifest(path, cfg)
            trace = job.read(path / "trace.json")
            rates, info = verify_trace(a, len(plan), trace)
            latest = verify_weights(path, row, model, cfg, trace)
            val[a, s] = ctrl.validate_val(cv, path, row)
            drift = monitor_check(cv.val, val[a, s], watch, trace["records"][-1])
            df = pd.read_csv(
                path / "train_scores.csv", float_precision="round_trip"
            ).set_index("beatmap_id", verify_integrity=True)
            np.testing.assert_array_equal(np.sort(df.index), data.all_charts)
            np.testing.assert_array_equal(
                df.n_frames, [ctx[0].frames[i] for i in df.index]
            )
            if not np.isfinite(df.score).all():
                raise ValueError(f"Nonfinite training score {path}")
            train[a, s] = df.loc[data.chart_ids, "score"].to_numpy()
            logs[f"{s}_{a}"] = dict(
                config=cfg,
                files=row["files"],
                result=digest(path / "result.json"),
                runtime=row["runtime"],
                state=row["state"],
                optimizer_end_sha=latest,
            )
            schedules.append(dict(model=a, seed=s, **info, **drift))
            curves.append(
                pd.DataFrame(
                    dict(
                        model=a,
                        seed=s,
                        step=np.arange(1, len(rates) + 1),
                        multiplier=rates,
                        cnn_lr=rates * 1e-4,
                        attention_od_lr=rates * 3e-4,
                    )
                )
            )
            checks.extend(
                dict(model=a, seed=s, pct=k * 5, **r)
                for k, r in enumerate(trace["records"], 1)
            )
    return (
        val,
        train,
        logs,
        pd.concat(curves, ignore_index=True),
        pd.DataFrame(checks),
        pd.DataFrame(schedules),
    )


def main():
    if tuple(run.ARMS) != ARMS:
        raise ValueError("Unexpected scheduler arms")
    missing = [
        f"{s}/{a}"
        for s in SEEDS
        for a in ARMS
        if not (run.ROOT / str(s) / a / "result.json").is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing endpoints: " + ", ".join(missing))
    cv = cal.CalibrationCV()
    masks = check_regions(cv, run.regions(cv.val))
    data = budget.coverage.TrainingSet(job.p4.load_records("train"))
    if len(data.full.y) != job.p4.manifest()["coverage"]["train"]["pairs"]:
        raise ValueError("Incomplete training comparisons")
    val, tr, logs, curves, checks, schedules = read_inputs(cv, masks, data)
    train = training(data, tr)
    table, effect = validation(cv, masks, val)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("train", train),
        ("validation", table),
        ("contrasts", effect),
        ("schedule", schedules),
        ("monitor", checks),
        ("rates", curves),
    ):
        frame.to_csv(OUT / (name + ".csv"), index=False)
    monitor, watch, held = masks
    details = dict(
        inputs=logs,
        primary=PARTS[0],
        secondary=PARTS[1],
        family_seed=cal.SEED,
        monitor_charts=int(monitor.sum()),
        monitor_pairs=int(watch.sum()),
        holdout_charts=int((~monitor).sum()),
        holdout_pairs=int(held.sum()),
        excluded_cross_pairs=int((~(watch | held)).sum()),
        fold_count=cal.N_FOLDS,
        bootstrap=study.DRAWS,
        train_pairs=len(data.full.y),
    )
    job.train.dump(OUT / "report.json", details)
    print("Outputs", OUT)
    print(
        train.groupby("model")[["nll", "mean_nll", "mean_minus_model"]].mean().round(6)
    )
    print(
        table[
            [
                "split",
                "model",
                "oof",
                "oof_mean",
                "oof_gain",
                "shape_var",
                "accuracy",
                "score_avg_refit",
                "raw",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    print(
        effect.query("split=='holdout' and metric=='oof'")
        .round(6)
        .to_string(index=False)
    )
    print(schedules.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
