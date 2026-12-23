"""SV35 training and out-of-fold validation diagnostics for fixed-budget runs.

Scores are unscaled chart scores, one row per seed in order 0, 1, 2. The
primary metric "oof" averages NLLs of separately calibrated single networks.
"oof_mean" is the NLL of their mean calibrated logit. "score_avg_refit"
averages scores before fitting a shared slope. All validation slopes are
cross-fitted on chart families. No duration cell refits its slope.

Contrasts use model minus reference. Account bootstrap and leave-family
diagnostics hold all fitted scales, model weights, and record weights fixed.
In split.csv, the fixed short-run ensemble is on the left of every contrast.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts import cnn_sv35_seed_lr_summary as ctrl

budget, study, SEEDS = ctrl.budget, ctrl.study, ctrl.SEEDS


def _matrix(scores, width, label):
    x = np.asarray(scores, dtype=np.float64)
    if x.shape != (len(SEEDS), width) or not np.isfinite(x).all():
        raise ValueError(f"Expected three complete score vectors for {label}")
    return x


def _train_row(full, scores):
    # Same record-weighted objective and beta=1 as in the gradient audit.
    losses = [full.loss_gradient(x)[0] for x in scores]
    ensemble = full.loss_gradient(scores.mean(axis=0))[0]
    return dict(
        train=np.mean(losses),
        train_sd=np.std(losses, ddof=1),
        train_mean=ensemble,
        train_gain=np.mean(losses) - ensemble,
        **{f"train_{s}": losses[s] for s in SEEDS},
    )


def _val_row(values, mask, weight):
    w = weight[mask]
    stats = {name: budget.avg(x[mask], w) for name, x in values.items()}
    singles = [stats[f"oof_{s}"] for s in SEEDS]
    np.testing.assert_allclose(np.mean(singles), stats["oof"], rtol=0, atol=1e-12)
    return dict(**stats, single_sd=np.std(singles, ddof=1))


def _paired(cv, losses, pairs, mask):
    """Use integer labels internally to prevent ambiguous concatenated keys."""
    ds = cv.val
    weight = ds.weight[mask]
    indices = {name: i for i, name in enumerate(losses)}
    values = {indices[k]: v[mask] for k, v in losses.items()}
    comparisons = [(indices[a], indices[b]) for a, b in pairs]
    intervals = study.account_intervals(
        ds.account[mask], weight, values, comparisons, study.DRAWS
    )
    sensitivity = study.leave_family(
        cv.family[ds.ia[mask]], cv.family[ds.ib[mask]], weight, values, comparisons
    )
    for i, j in comparisons:
        key = f"{i}-{j}"
        lo, hi = intervals[key]
        yield dict(
            value=budget.avg(values[i], weight),
            control=budget.avg(values[j], weight),
            delta=budget.avg(values[i] - values[j], weight),
            account_lo=lo,
            account_hi=hi,
            **sensitivity[key],
        )


def _seed_deltas(row, ref, metric):
    delta = [row[f"{metric}_{s}"] - ref[f"{metric}_{s}"] for s in SEEDS]
    return {
        f"{metric}_delta_sd": np.std(delta, ddof=1),
        **{f"{metric}_delta_{s}": delta[s] for s in SEEDS},
    }


def _contrasts(cv, values, scores, pairs, mask, *, full):
    losses = {name: metrics["oof"] for name, metrics in values.items()}
    for (a, b), result in zip(pairs, _paired(cv, losses, pairs, mask), strict=True):
        left, right = scores[a], scores[b]
        row = dict(
            model=a,
            reference=b,
            metric="oof",
            **result,
            **_seed_deltas(left, right, "oof"),
            raw_delta=left["raw"] - right["raw"],
            oof_mean_delta=left["oof_mean"] - right["oof_mean"],
            shape_var_delta=left["shape_var"] - right["shape_var"],
        )
        if full:
            row.update(
                train_delta=left["train"] - right["train"],
                **_seed_deltas(left, right, "train"),
            )
        yield row


def _split(cv, split_val, values):
    fixed, _ = budget.val_row(cv, split_val)
    strategies = ("oof_mean", "score_avg_refit")
    losses = {("short", kind): fixed[kind] for kind in strategies}
    pairs = []
    for arm, metrics in values.items():
        for scope in ("oof", "oof_0"):
            losses[("long", arm, scope)] = metrics[scope]
            for kind in strategies:
                pairs.append((("short", kind), ("long", arm, scope)))
    rows = _paired(cv, losses, pairs, cv.masks["all"])
    for ((_, kind), (_, arm, scope)), row in zip(pairs, rows, strict=True):
        yield dict(model="split", method=kind, reference=arm, scope=scope, **row)


def analyze(cv, data, train, val, dest, pairs, split_val=None):
    """Write and return summary, contrasts, lengths, length_contrasts and split.

    train and val map the same model names to 3-by-chart score matrices in
    data.chart_ids and cv.val.ids order, respectively. pairs is an iterable
    of (model, reference). Optional split_val holds the three unscaled short
    members of the fixed parent-0 split, in cv.val.ids order.
    """
    ds = cv.val
    if ds.split != "val":
        raise ValueError("Validation predictions only")
    coverage = study.p4.manifest()["coverage"]
    if (
        len(ds.y) != coverage["val"]["pairs"]
        or len(data.full.y) != coverage["train"]["pairs"]
        or len(ds.ids) != coverage["val"]["charts"]
        or len(data.chart_ids) != coverage["train"]["comparable_charts"]
    ):
        raise ValueError("Incomplete SV35 train or validation objective")
    if not train or train.keys() != val.keys():
        raise ValueError("Mismatched models")
    pairs = [(a, b) for a, b in pairs]
    if len(set(pairs)) != len(pairs) or any(
        a not in train or b not in train or a == b for a, b in pairs
    ):
        raise ValueError("Unknown, self or duplicate comparison")
    if split_val is not None:
        split_val = _matrix(split_val, len(ds.ids), "split")
    summary, values = {}, {}
    for arm in train:
        x = _matrix(train[arm], len(data.chart_ids), arm)
        y = _matrix(val[arm], len(ds.ids), arm)
        metrics, _ = budget.val_row(cv, y)
        values[arm] = metrics
        summary[arm] = dict(
            model=arm,
            **_train_row(data.full, x),
            **_val_row(metrics, cv.masks["all"], ds.weight),
        )

    lengths, length_contrasts = [], []
    for group in study.CELLS:
        mask = cv.masks[group]
        info = dict(
            group=group,
            pairs=int(mask.sum()),
            share=float(ds.weight[mask].sum() / ds.weight.sum()),
        )
        scores = {k: _val_row(v, mask, ds.weight) for k, v in values.items()}
        for arm, row in scores.items():
            lengths.append(dict(model=arm, **info, **row))
        for row in _contrasts(cv, values, scores, pairs, mask, full=False):
            length_contrasts.append(
                dict(**info, **row, contribution=info["share"] * row["delta"])
            )
    effects = _contrasts(cv, values, summary, pairs, cv.masks["all"], full=True)
    tables = {
        "summary": pd.DataFrame(list(summary.values())),
        "contrasts": pd.DataFrame(effects),
        "lengths": pd.DataFrame(lengths),
        "length_contrasts": pd.DataFrame(length_contrasts),
        "split": pd.DataFrame(
            _split(cv, split_val, values) if split_val is not None else [],
            columns=[
                "model",
                "method",
                "reference",
                "scope",
                "value",
                "control",
                "delta",
                "account_lo",
                "account_hi",
                "min",
                "max",
                "min_without",
                "max_without",
            ],
        ),
    }
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        if not np.isfinite(table.select_dtypes("number").to_numpy()).all():
            raise ValueError(f"Nonfinite metrics in {name}")
        ctrl.job.train.save_file(
            dest / f"{name}.csv", lambda p: table.to_csv(p, index=False)
        )
    return tables
