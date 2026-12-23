"""SV35 fixed-compute split comparisons, always on the parent-0 schedule.

The main validation metric oof_mean is the NLL after averaging members'
individually cross-fitted logits. oof is their mean single-member NLL.
The alternative score_avg_refit fits one cross-fitted slope to the pooled
raw scores. Plan and full training losses always use beta=1. A member's
plan loss is on the whole common 300k schedule, including other members'
batches. Only own and own_pooled restrict training losses to batches assigned
to that member. Intervals condition on fixed checkpoints and fitted slopes.

The separate subset diagnostic holds member training fixed and varies the
number of members used. Its nominal budget fraction is size/k. The actual
number of complete batches can differ slightly from this fraction.
"""

from itertools import combinations
import math
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import cnn_sv35_opt_metrics as opt, cnn_sv35_seed_pool_train as pool

ctrl, study, avg = opt.ctrl, opt.study, opt.budget.avg
MAX_SUBSETS = 100
SUBSET_SEED = 20261217
METRICS = ("oof_mean", "score_avg_refit", "raw_mean", "oof")


def subsets(k, size):
    """Return all small designs, otherwise a seeded uniform draw without replacement."""
    if not 1 <= size <= k:
        raise ValueError("Invalid subset size")
    if math.comb(k, size) <= MAX_SUBSETS:
        return list(combinations(range(k), size))
    rng = np.random.default_rng(np.random.SeedSequence([SUBSET_SEED, k, size]))
    choices = set()
    while len(choices) < MAX_SUBSETS:
        choices.add(tuple(sorted(rng.choice(k, size=size, replace=False).tolist())))
    return sorted(choices)


def _loss(z, y):
    return np.logaddexp(0, z) - y * z


def _diagnostic(ds, logits, individual, members):
    """Use the original member calibrations for every subset, with no selection."""
    k = len(logits)
    size = 1
    while True:
        choices = subsets(k, size)
        group = dict(k=k, size=size, budget_fraction=size / k)
        draws = []
        for subset in choices:
            indices = list(subset)
            pooled = logits[indices].mean(0)
            score = avg(_loss(pooled, ds.y), ds.weight)
            single = float(individual[indices].mean())
            draws.append(
                dict(
                    **group,
                    members=",".join(map(str, subset)),
                    pairs=sum(members[i]["pairs"] for i in subset),
                    steps=sum(members[i]["steps"] for i in subset),
                    oof=single,
                    oof_mean=score,
                    oof_gain=single - score,
                )
            )
        scores = [row["oof_mean"] for row in draws]
        counts = [row["pairs"] for row in draws]
        count = math.comb(k, size)
        summary = dict(
            **group,
            combinations=count,
            draws=len(draws),
            mode="all" if count == len(draws) else "uniform",
            mean_pairs=np.mean(counts),
            min_pairs=min(counts),
            max_pairs=max(counts),
            oof=np.mean([row["oof"] for row in draws]),
            oof_mean=np.mean(scores),
            oof_gain=np.mean([row["oof_gain"] for row in draws]),
            subset_sd=np.std(scores),
        )
        yield summary, draws
        if size == k:
            break
        size = min(3 * size, k)


def _validation(cv, scores):
    ds = cv.val
    raw = scores[:, ds.ib] - scores[:, ds.ia]
    beta = np.stack(
        [cv.crossfit(s, include_length=False)["global_beta"] for s in scores]
    )
    logits = raw * beta
    single, unscaled = _loss(logits, ds.y), _loss(raw, ds.y)
    pooled = _loss(logits.mean(0), ds.y)
    refit = cv.crossfit(scores.mean(0), include_length=False)["global_loss"]
    per_pair = dict(
        oof_mean=pooled,
        score_avg_refit=refit,
        raw_mean=_loss(raw.mean(0), ds.y),
        oof=single.mean(0),
        raw=unscaled.mean(0),
        disagree=np.ptp(np.sign(raw), axis=0) > 0,
        logit_var=np.var(logits, axis=0),
    )
    per_pair["oof_gain"] = per_pair["oof"] - pooled
    per_pair["raw_gain"] = per_pair["raw"] - per_pair["raw_mean"]
    if min(per_pair["oof_gain"].min(), per_pair["raw_gain"].min()) < -1e-10:
        raise ValueError("Inconsistent pooled loss")
    individual = np.average(single, axis=1, weights=ds.weight)
    members = [
        dict(
            member=i,
            oof=loss,
            raw=avg(unscaled[i], ds.weight),
            beta_avg=avg(beta[i], ds.weight),
        )
        for i, loss in enumerate(individual)
    ]
    return per_pair, members, logits, individual


def _train(obj, scores, key, members):
    single = [obj.loss_gradient(s)[0] for s in scores]
    pooled = obj.loss_gradient(scores.mean(0))[0]
    for row, loss in zip(members, single, strict=True):
        row[key] = loss
    return {
        key: pooled,
        key + "_single": np.mean(single),
        key + "_gain": np.mean(single) - pooled,
    }


def _assigned(plan, pivot, chart_ids, x, members):
    """Round-robin complete batches, restarting indexing at the H60 transition."""
    k = len(members)
    pooled = x.mean(0)
    for i, row in enumerate(members):
        warm, joint = plan[i:pivot:k], plan[pivot + i :: k]
        if not warm or not joint:
            raise ValueError("Each member must have batches in both stages")
        assigned = pool.objective(warm + joint, chart_ids)
        row.update(
            pairs=len(assigned.y),
            steps=len(warm) + len(joint),
            own=assigned.loss_gradient(x[i])[0],
            own_pooled=assigned.loss_gradient(pooled)[0],
        )


def _matrix(scores, k, width):
    x = np.asarray(scores, dtype=np.float64)
    if x.shape != (k, width) or not np.isfinite(x).all():
        raise ValueError(f"Expected {k} complete score vectors")
    return x


def _pairs(ks):
    return [
        (k, r) for i, k in enumerate(ks) if i for r in dict.fromkeys((ks[i - 1], 1))
    ]


def nested_splits(ds, by_k, members):
    """Compare a single model with its three children on the same batches.

    If the parent gets batch indices i mod k, its children get indices
    i, i+k and i+2k mod 3k. This holds independently in each training stage.
    """
    lookup = {(r["k"], r["member"]): r for r in members}
    rows = []
    for k, parents in sorted(by_k.items()):
        if 3 * k not in by_k:
            continue
        for i, base in enumerate(parents):
            ids = [i, i + k, i + 2 * k]
            parent = lookup[k, i]
            for key in ("pairs", "steps"):
                if sum(lookup[3 * k, j][key] for j in ids) != parent[key]:
                    raise ValueError("Nested budgets differ")
            logits = by_k[3 * k][ids]
            single = avg(_loss(base, ds.y), ds.weight)
            child_avg = avg(_loss(logits, ds.y).mean(0), ds.weight)
            pooled = avg(_loss(logits.mean(0), ds.y), ds.weight)
            rows.append(
                dict(
                    parent_k=k,
                    parent=i,
                    children=",".join(map(str, ids)),
                    pairs=parent["pairs"],
                    steps=parent["steps"],
                    single=single,
                    child_avg=child_avg,
                    pooled=pooled,
                    gain=child_avg - pooled,
                    delta=pooled - single,
                )
            )
    return pd.DataFrame(rows)


def _contrasts(cv, scores, pairs, mask, metrics):
    """Positive delta means higher NLL at larger k."""
    for metric in metrics:
        values = {k: losses[metric] for k, losses in scores.items()}
        effects = opt._paired(cv, values, pairs, mask)
        for (k, ref), row in zip(pairs, effects, strict=True):
            yield dict(k=k, reference=ref, metric=metric, **row)


def _validate(cv, data, plan, train, val):
    if cv.val.split != "val":
        raise ValueError("Validation predictions only")
    meta = study.p4.manifest()
    coverage = meta["coverage"]
    if (
        len(cv.val.y) != coverage["val"]["pairs"]
        or len(cv.val.ids) != coverage["val"]["charts"]
        or len(data.full.y) != coverage["train"]["pairs"]
        or len(data.chart_ids) != coverage["train"]["comparable_charts"]
    ):
        raise ValueError("Incomplete SV35 comparison set")
    if pool.plan_digest(plan) != meta["plans"]["0"]["sha256"]:
        raise ValueError("Wrong parent schedule")
    if (
        1 not in train
        or train.keys() != val.keys()
        or any(type(k) is not int or k < 1 for k in train)
    ):
        raise ValueError("Need matching member counts and a single-model control")
    return meta["plans"]["0"]["warm"][0]


def analyze(cv, data, plan, train, val, dest):
    """Return and write tables. Inputs map k to raw scores in member order.

    The column order is data.chart_ids for train and cv.val.ids for val.
    Each k represents the complete fixed-budget ensemble, including k=1.
    """
    pivot = _validate(cv, data, plan, train, val)
    common = pool.objective(plan, data.chart_ids)
    ds = cv.val
    ks = sorted(train)
    pairs = _pairs(ks)
    summary, members, diagnostics, draws = [], [], [], []
    metrics, calibrated = {}, {}
    for k in ks:
        x = _matrix(train[k], k, len(data.chart_ids))
        y = _matrix(val[k], k, len(ds.ids))
        values, rows, logits, singles = _validation(cv, y)
        metrics[k] = values
        calibrated[k] = logits
        summary.append(
            dict(
                k=k,
                member_sd=singles.std(),
                **{m: avg(v, ds.weight) for m, v in values.items()},
                **_train(data.full, x, "train", rows),
                **_train(common, x, "plan", rows),
            )
        )
        _assigned(plan, pivot, data.chart_ids, x, rows)
        members.extend(dict(k=k, **row) for row in rows)
        for cohort, records in _diagnostic(ds, logits, singles, rows):
            diagnostics.append(cohort)
            draws.extend(records)
        np.testing.assert_allclose(
            diagnostics[-1]["oof_mean"], summary[-1]["oof_mean"], rtol=0, atol=1e-12
        )

    by_k = {row["k"]: row for row in summary}
    contrasts = list(_contrasts(cv, metrics, pairs, cv.masks["all"], METRICS))
    for row in contrasts:
        left, right = by_k[row["k"]], by_k[row["reference"]]
        for key in ("train", "plan", "oof", "oof_gain"):
            row[key + "_delta"] = left[key] - right[key]
        if row["metric"] == "oof_mean":
            np.testing.assert_allclose(
                row["delta"],
                row["oof_delta"] - row["oof_gain_delta"],
                rtol=0,
                atol=1e-12,
            )
    lengths, length_contrasts = [], []
    for group in study.CELLS:
        mask = cv.masks[group]
        w = ds.weight[mask]
        info = dict(group=group, pairs=int(mask.sum()), share=w.sum() / ds.weight.sum())
        for k, v in metrics.items():
            lengths.append(
                dict(k=k, **info, **{m: avg(a[mask], w) for m, a in v.items()})
            )
        for row in _contrasts(cv, metrics, pairs, mask, ("oof_mean",)):
            length_contrasts.append(
                dict(**info, **row, contribution=info["share"] * row["delta"])
            )
    tables = dict(
        summary=pd.DataFrame(summary),
        members=pd.DataFrame(members),
        contrasts=pd.DataFrame(contrasts),
        subsets=pd.DataFrame(diagnostics),
        subset_draws=pd.DataFrame(draws),
        nested=nested_splits(ds, calibrated, members),
        lengths=pd.DataFrame(lengths),
        length_contrasts=pd.DataFrame(length_contrasts),
    )
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if not np.isfinite(table.select_dtypes("number").to_numpy()).all():
            raise ValueError(f"Nonfinite metrics in {name}")
        ctrl.job.train.save_file(
            dest / f"{name}.csv", lambda p: table.to_csv(p, index=False)
        )
    return tables
