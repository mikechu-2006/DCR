"""Equal-budget 3x300k and 9x100k comparisons on the three original SV35 plans.

oof_mean averages independently family-cross-fitted logits before NLL.
oof averages individual NLLs. The gain decomposes into averaging within
each parent schedule and then across parents. parent_mean averages the
three separately pooled parent losses. score_avg_refit instead
cross-fits a shared slope on pooled scores. raw_mean, train and plan use
unscaled pooled scores. In parents.csv, plan covers the selected parent
schedules. Member own and own_parent_pooled use that member's assigned
updates for the member and its parent group. All intervals hold slopes fixed.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import cnn_sv35_opt_divide_metrics as split

ctrl, pool, study, avg = split.ctrl, split.pool, split.study, split.avg
PER_PARENT = {"long": 1, "fixed": 3, "sqrt": 3}
PAIRS = (("fixed", "long"), ("sqrt", "long"), ("sqrt", "fixed"))
PARENTS = (0, 1, 2)
MAIN = ("oof_mean", "oof", "oof_gain", "score_avg_refit", "raw_mean", "raw")


def _inputs(cv, data, plans, train, val):
    if (
        train.keys() != PER_PARENT.keys()
        or train.keys() != val.keys()
        or len(plans) != 3
    ):
        raise ValueError("Expected long, fixed and sqrt with all three parent plans")
    manifest = study.p4.manifest()
    meta, coverage = manifest["plans"], manifest["coverage"]
    if (
        cv.val.split != "val"
        or len(cv.val.y) != coverage["val"]["pairs"]
        or len(cv.val.ids) != coverage["val"]["charts"]
        or len(data.full.y) != coverage["train"]["pairs"]
        or len(data.chart_ids) != coverage["train"]["comparable_charts"]
    ):
        raise ValueError("Expected all SV35 training and validation comparisons")
    for i, plan in enumerate(plans):
        if pool.plan_digest(plan) != meta[str(i)]["sha256"]:
            raise ValueError(f"Incorrect parent plan {i}")
    return [meta[str(i)]["warm"][0] for i in PARENTS]


def _group(cv, scores, logits, parents):
    """Use the same member calibrations in every parent subset."""
    ds = cv.val
    z = logits[list(parents)]
    raw = scores[list(parents)].reshape(-1, len(ds.ids))
    diff = raw[:, ds.ib] - raw[:, ds.ia]
    single = split._loss(z, ds.y).mean((0, 1))
    parent = split._loss(z.mean(1), ds.y).mean(0)
    pooled = split._loss(z.mean((0, 1)), ds.y)
    refit = (
        cv.crossfit(raw.mean(0), include_length=False)["global_loss"]
        if len(raw) > 1
        else pooled
    )
    return dict(
        oof_mean=pooled,
        oof=single,
        oof_gain=single - pooled,
        parent_mean=parent,
        within_gain=single - parent,
        between_gain=parent - pooled,
        score_avg_refit=refit,
        raw_mean=split._loss(diff.mean(0), ds.y),
        raw=split._loss(diff, ds.y).mean(0),
        logit_var=z.var((0, 1)),
        parent_logit_var=z.mean(1).var(0),
    )


def _triples(ds, logits):
    """All ways to use three of the nine short members, without recalibration.

    Each triple occurs equally often in the 280 partitions into three triples.
    Their mean loss measures the effect of regrouping, not a matched schedule.
    """
    for name, z in logits.items():
        if z.shape[1] != 3:
            continue
        flat = z.reshape(9, -1)
        for triple in combinations(range(9), 3):
            mean = flat[list(triple)].mean(0)
            yield dict(
                model=name,
                members=",".join(map(str, triple)),
                same_plan=triple[0] // 3 == triple[-1] // 3,
                oof_mean=avg(split._loss(mean, ds.y), ds.weight),
            )


def _report(cv, results, mask, info, counts, extra, metrics):
    w = cv.val.weight[mask]
    rows, effects = {}, []
    for model, values in results.items():
        stats = {key: avg(v[mask], w) for key, v in values.items()}
        rows[model] = dict(
            model=model, k=counts[model], **info, **stats, **extra.get(model, {})
        )
    for method in metrics:
        losses = {key: r[method] for key, r in results.items()}
        for (a, b), effect in zip(
            PAIRS, split.opt._paired(cv, losses, PAIRS, mask), strict=True
        ):
            delta = {
                key + "_delta": rows[a][key] - rows[b][key]
                for key in (
                    "oof",
                    "oof_gain",
                    "within_gain",
                    "between_gain",
                    "train",
                    "plan",
                )
                if key in rows[a]
            }
            if method == "oof_mean":
                np.testing.assert_allclose(
                    effect["delta"],
                    delta["oof_delta"]
                    - delta["within_gain_delta"]
                    - delta["between_gain_delta"],
                    rtol=0,
                    atol=1e-12,
                )
            effects.append(
                dict(model=a, reference=b, metric=method, **info, **effect, **delta)
            )
    return list(rows.values()), effects


def analyze(cv, data, plans, train, val, dest):
    """Write CSVs and return their DataFrames. Rows are contiguous by parent.

    train and val each map long, fixed, sqrt to original chart scores, in
    data.chart_ids and cv.val.ids order. plans contains training schedules
    for seeds 0, 1 and 2, including both training stages.
    """
    pivots = _inputs(cv, data, plans, train, val)
    objectives = [pool.objective(plan, data.chart_ids) for plan in plans]
    common = pool.join(*objectives)
    members, training, scores, logits, x = [], {}, {}, {}, {}
    for model, n in PER_PARENT.items():
        y = split._matrix(val[model], 3 * n, len(cv.val.ids))
        x[model] = split._matrix(train[model], 3 * n, len(data.chart_ids))
        beta = np.stack(
            [cv.crossfit(row, include_length=False)["global_beta"] for row in y]
        )
        raw = y[:, cv.val.ib] - y[:, cv.val.ia]
        z = raw * beta
        scores[model] = y.reshape(3, n, -1)
        logits[model] = z.reshape(3, n, -1)
        rows = [
            dict(
                model=model,
                member=i,
                parent=i // n,
                slot=i % n,
                oof=avg(split._loss(v, cv.val.y), cv.val.weight),
                raw=avg(split._loss(raw[i], cv.val.y), cv.val.weight),
                beta_avg=avg(beta[i], cv.val.weight),
            )
            for i, v in enumerate(z)
        ]
        training[model] = dict(
            **split._train(data.full, x[model], "train", rows),
            **split._train(common, x[model], "plan", rows),
        )
        for i, plan in enumerate(plans):
            block = slice(n * i, n * (i + 1))
            split._assigned(
                plan, pivots[i], data.chart_ids, x[model][block], rows[block]
            )
        for row in rows:
            row["own_parent_pooled"] = row.pop("own_pooled")
        members.extend(rows)

    def compare(ids):
        return {
            model: _group(cv, scores[model], logits[model], ids) for model in PER_PARENT
        }

    def budget(ids):
        return dict(
            parents="+".join(f"p{i}" for i in ids),
            n_parents=len(ids),
            pairs=sum(len(objectives[i].y) for i in ids),
            steps=sum(len(plans[i]) for i in ids),
        )

    counts = {a: n * 3 for a, n in PER_PARENT.items()}
    all_mask = cv.masks["all"]
    values = compare(PARENTS)
    summary, contrasts = _report(
        cv,
        values,
        all_mask,
        budget(PARENTS),
        counts,
        training,
        (*MAIN, "parent_mean", "within_gain", "between_gain"),
    )
    parents, parent_contrasts, lengths, length_contrasts = [], [], [], []
    for size in (1, 2):
        for ids in combinations(PARENTS, size):
            shared = pool.join(*(objectives[i] for i in ids))
            extra = {}
            for a, n in PER_PARENT.items():
                subset = x[a].reshape(3, n, -1)[list(ids)].mean((0, 1))
                extra[a] = dict(plan=shared.loss_gradient(subset)[0])
            rows, diffs = _report(
                cv,
                compare(ids),
                all_mask,
                budget(ids),
                {a: n * size for a, n in PER_PARENT.items()},
                extra,
                MAIN,
            )
            parents.extend(rows)
            parent_contrasts.extend(diffs)
    for cell in study.CELLS:
        mask = cv.masks[cell]
        share = cv.val.weight[mask].sum() / cv.val.weight.sum()
        info = dict(group=cell, share=share, pairs=int(mask.sum()))
        rows, diffs = _report(cv, values, mask, info, counts, {}, ("oof_mean",))
        lengths.extend(rows)
        length_contrasts.extend(
            dict(**d, contribution=share * d["delta"]) for d in diffs
        )
    tables = dict(
        summary=summary,
        contrasts=contrasts,
        members=members,
        triples=list(_triples(cv.val, logits)),
        parents=parents,
        parent_contrasts=parent_contrasts,
        lengths=lengths,
        length_contrasts=length_contrasts,
    )
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for key, records in tables.items():
        table = pd.DataFrame(records)
        if not np.isfinite(table.select_dtypes("number").to_numpy()).all():
            raise ValueError(f"Nonfinite metrics in {key}")
        ctrl.job.train.save_file(
            dest / f"{key}.csv", lambda p: table.to_csv(p, index=False)
        )
        tables[key] = table
    return tables
