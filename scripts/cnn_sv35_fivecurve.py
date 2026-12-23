"""Average all subsets of the five independent SV35 H60 models.

"raw" fits one validation slope to the subset's mean score. "logit" keeps each
member's validation slope fixed before averaging. k-model metrics are averages
of metrics over subsets, so each seed has the same marginal representation.
The original 012 ensemble is separately tracked. Positive gain = lower NLL.
"""

from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_length as study  # noqa: E402

p4 = study.p4
ROOT = p4.RUN_DIR / "seedmerge"
OUT = ROOT / "curve"
ORIGINAL = (0, 1, 2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_info(seed):
    if seed in ORIGINAL:
        return p4.manifest()["plans"][str(seed)]
    from dcr.cnn_history_train import plan_digest

    plan = p4.training_plan(seed)
    seen = np.cumsum([0] + [len(row[1]) for row in plan])
    warm = int(np.searchsorted(seen, 100000))
    return dict(
        sha256=plan_digest(plan),
        warm=[warm, int(seen[warm])],
        end=[len(plan), int(seen[-1])],
    )


def checked_scores(seed, val, test, frames):
    folder = (study.ROOT if seed in ORIGINAL else ROOT) / str(seed) / "H60"
    row = json.loads((folder / "result.json").read_text())
    meta = json.loads((folder / "test_meta.json").read_text())
    plan = plan_info(seed)
    expected = dict(
        seed=seed,
        arm="H60",
        stage="joint",
        protocol=p4.PROTOCOL,
        protocol_sha256=digest(p4.SPLIT_INFO),
        schedule_sha256=plan["sha256"],
        steps=plan["end"][0],
        views=plan["end"][1],
        budget=300000,
        sv=False,
        od_input="head",
        power=2,
        scale=0.4,
        primary="full",
        active_cnn_channels=12,
        active_raw_channels=0,
        parameters=578274,
        field=6001,
        checkpoint_sha256=digest(folder / "final.pt"),
    )
    if not expected.items() <= row.items() or any(
        row[k] != meta[k] for k in ("arm", "seed", "checkpoint_sha256")
    ):
        raise ValueError(f"Unmatched H60 checkpoint or schedule at {folder}")
    for probe, milestone in zip(
        (row["probes"][0], row["probes"][-1]), ("warm", "end"), strict=True
    ):
        if [probe["step"], probe["views"]] != plan[milestone]:
            raise ValueError(f"Invalid {milestone} probe at {folder}")
    scores = {}
    for ds, record in ((val, row), (test, meta)):
        path = folder / f"{ds.split}_scores.csv"
        if digest(path) != record[f"{ds.split}_scores_sha256"]:
            raise ValueError(f"Stale predictions at {path}")
        frame = pd.read_csv(path, float_precision="round_trip").set_index(
            "beatmap_id", verify_integrity=True
        )
        scores[ds.split] = ds.vector(frame.score.to_dict())
        np.testing.assert_array_equal(
            frame.loc[ds.ids, "n_frames"], [frames[i] for i in ds.ids]
        )
    check = val.evaluate(dict(zip(val.ids, scores["val"], strict=True)))
    for k, v in check.items():
        np.testing.assert_allclose(v, row["validation"][k], atol=1e-8, rtol=0)
    info = {
        k: row[k]
        for k in (
            "checkpoint_sha256",
            "warm_sha256",
            "schedule_sha256",
            "init_sha256",
            "attn_init_sha256",
            "val_scores_sha256",
            "steps",
            "views",
        )
    }
    info.update(test_scores_sha256=meta["test_scores_sha256"], validation=check)
    return scores, info


def coefficients(val, scores):
    """Each returned vector acts on chart scores, before constructing pairs."""
    if val.split != "val":
        raise ValueError("Fit all slopes on validation only")
    n = len(scores)
    beta = {}
    for k in range(1, n + 1):
        for sub in combinations(range(n), k):
            mean_score = scores[list(sub)].mean(axis=0)
            beta[sub] = val.evaluate(dict(zip(val.ids, mean_score, strict=True)))[
                "beta"
            ]
    individual = np.array([beta[(s,)] for s in range(n)])
    result = {"raw": {}, "logit": {}}
    for sub, b in beta.items():
        w = np.zeros(n)
        w[list(sub)] = 1 / len(sub)
        result["raw"][sub] = w * b
        result["logit"][sub] = w * individual
    return result


def panels(ds, scores, coefs):
    """Compute each subset once, keeping just k-wise pair averages and 012."""
    n = len(scores)
    means, rows = {}, {}
    for k in range(1, n + 1):
        subs = list(combinations(range(n), k))
        avg = np.zeros((2, len(ds.y)))
        for sub in subs:
            w = coefs[sub]
            d = w @ scores
            loss = ds.losses(d, 1.0)
            acc = (np.sign(d[ds.ib] - d[ds.ia]) + 1) / 2 == ds.y
            avg[0] += loss
            avg[1] += acc
            if sub == ORIGINAL:
                means["original"] = np.stack([loss, acc])
            rows[sub] = dict(
                members="+".join(map(str, sub)),
                k=k,
                nll=float(np.average(loss, weights=ds.weight)),
                accuracy=float(np.average(acc, weights=ds.weight)),
                coefficients=json.dumps(w.tolist()),
            )
        means[f"k{k}"] = avg / len(subs)
    return means, rows


def increments(rows, n):
    """Every feasible one-seed addition. These overlapping draws are descriptive."""
    for sub, row in rows.items():
        for i in range(n):
            if i not in sub:
                larger = rows[tuple(sorted((*sub, i)))]
                yield dict(
                    k=len(sub),
                    before=row["members"],
                    added=i,
                    after=larger["members"],
                    gain=row["nll"] - larger["nll"],
                    acc_change=larger["accuracy"] - row["accuracy"],
                )


def summarize(rows, n, method):
    full = rows[tuple(range(n))]["nll"]
    nested = list(increments(rows, n))
    for k in range(1, n + 1):
        subset = [row for row in rows.values() if row["k"] == k]
        nll = np.array([row["nll"] for row in subset])
        gains = [x["gain"] for x in nested if x["k"] == k - 1]
        mean_gain = None
        if gains:
            mean_gain = float(np.mean(gains))
            # In balanced subset means the logit loss is nonincreasing by convexity.
            if method == "logit" and mean_gain < -1e-12:
                raise ValueError("The balanced logit curve failed Jensen's inequality")
        yield dict(
            k=k,
            subsets=len(subset),
            mean_nll=nll.mean(),
            min_nll=nll.min(),
            max_nll=nll.max(),
            mean_acc=np.mean([r["accuracy"] for r in subset]),
            gain_from_prev=mean_gain,
            additions=len(gains),
            helpful_additions=sum(g > 0 for g in gains),
            gain_to_full=nll.mean() - full,
            beaten_by_full=int((nll > full).sum()),
        )


def marginal_scale(val, scores, logit_weights):
    """Validation-only approximation for *balanced*, fixed-logit gains.

    For a pool of n fixed logits with sample variance s², the variance of a
    uniform k-subset mean is s²(1/k - 1/n). Expanding the loss at the pool
    mean predicts gain A (1/k - 1/j) for k < j. Replacing its curvature by
    1/4 gives an upper bound within the observed pool by Jensen on nested
    subsets. Applying A to future independent seeds is only a heuristic.
    """
    if val.split != "val":
        raise ValueError("Estimate diminishing returns on validation only")
    n = len(scores)
    slopes = np.array([logit_weights[(i,)][i] for i in range(n)])
    logits = (scores[:, val.ib] - scores[:, val.ia]) * slopes[:, None]
    p = expit(logits.mean(axis=0))
    s2 = logits.var(axis=0, ddof=1)
    return dict(
        members=n,
        quadratic=float(np.average(0.5 * p * (1 - p) * s2, weights=val.weight)),
        curvature_bound_in_pool=float(np.average(s2 / 8, weights=val.weight)),
    )


def contrasts(ds, means, n, family):
    """Positive values are gains. CIs hold seed pool, charts and slopes fixed."""
    pairs = [(f"k{k}", f"k{k + 1}") for k in range(1, n)]
    pairs.append(("k1", f"k{n}"))
    if n > 3:
        pairs.extend([("k3", f"k{n}"), ("original", f"k{n}"), ("original", "k3")])
    vals = {k: v[0] for k, v in means.items()}
    vals.update({f"err_{k}": 1 - v[1] for k, v in means.items()})
    keys = pairs + [("err_" + x, "err_" + y) for x, y in pairs]
    ci = study.account_intervals(ds.account, ds.weight, vals, keys, study.DRAWS)
    leave = study.leave_family(family[ds.ia], family[ds.ib], ds.weight, vals, keys)
    for a, b in keys:
        key = f"{a}-{b}"
        yield dict(
            before=a.removeprefix("err_"),
            after=b.removeprefix("err_"),
            metric="acc_increase" if a.startswith("err_") else "nll_decrease",
            gain=np.average(vals[a] - vals[b], weights=ds.weight),
            lo=ci[key][0],
            hi=ci[key][1],
            **leave[key],
        )


def by_length(ds, means, n, masks):
    for group, mask in masks.items():
        weights = ds.weight[mask]
        for base in ("original", "k3") if n > 3 else ("k1",):
            old, full = means[base][:, mask], means[f"k{n}"][:, mask]
            yield dict(
                group=group,
                before=base,
                after=f"k{n}",
                pairs=int(mask.sum()),
                share=weights.sum() / ds.weight.sum(),
                base_nll=np.average(old[0], weights=weights),
                full_nll=np.average(full[0], weights=weights),
                gain=np.average(old[0] - full[0], weights=weights),
                acc_change=np.average(full[1] - old[1], weights=weights),
            )


def run(archived=False):
    n = 3 if archived else 5
    out = OUT / "archived" if archived else OUT
    val, test = p4.evaluation("val"), p4.evaluation("test")
    frames = p4.ChartCache().frames
    models, inputs = zip(
        *(checked_scores(s, val, test, frames) for s in range(n)), strict=True
    )
    for key in (
        "checkpoint_sha256",
        "warm_sha256",
        "schedule_sha256",
        "init_sha256",
        "attn_init_sha256",
    ):
        if len({item[key] for item in inputs}) != n:
            raise ValueError(f"Shared seed component {key}")
    tab = p4.chart_table()
    validation = np.stack([m["val"] for m in models])
    weights = coefficients(val, validation)
    scales = [
        marginal_scale(val, validation[:k], weights["logit"]) for k in sorted({3, n})
    ]
    tables = {k: [] for k in ("subsets", "nested", "curve", "contrasts", "groups")}
    for ds in (val, test):
        x = np.stack([m[ds.split] for m in models])
        meta = tab.loc[ds.ids]
        masks = study.duration_masks(ds, [frames[i] for i in ds.ids])
        zero = meta.exposed.to_numpy() == 0
        masks["zero"] = zero[ds.ia] & zero[ds.ib]
        for method, coef in weights.items():
            means, rows = panels(ds, x, coef)
            for key, records in (
                ("subsets", rows.values()),
                ("nested", increments(rows, n)),
                ("curve", summarize(rows, n, method)),
                ("contrasts", contrasts(ds, means, n, meta.beatmapset_id.to_numpy())),
                ("groups", by_length(ds, means, n, masks)),
            ):
                tables[key].extend(
                    dict(split=ds.split, method=method, **row) for row in records
                )
    out.mkdir(parents=True, exist_ok=True)
    logit_curve = {
        r["k"]: r["mean_nll"]
        for r in tables["curve"]
        if r["method"] == "logit" and r["split"] == "val"
    }
    projections = []
    for scale in scales:
        for k, j in ((1, 2), (2, 3), (3, 4), (4, 5), (3, 5), (5, 6), (5, 10)):
            delta = 1 / k - 1 / j
            observed = logit_curve[k] - logit_curve[j] if j <= n else None
            if scale["members"] == n and observed is not None:
                if observed > delta * scale["curvature_bound_in_pool"] + 1e-12:
                    raise ValueError(
                        "Logit gain violates the within-pool curvature bound"
                    )
            projections.append(
                dict(
                    estimate_from=scale["members"],
                    before=k,
                    after=j,
                    quadratic_gain=delta * scale["quadratic"],
                    observed_pool=n,
                    observed_gain=observed,
                )
            )
    tables["val_logit_projection"] = projections
    for key, records in tables.items():
        df = pd.DataFrame(records)
        df.to_csv(out / (key + ".csv"), index=False)
        if key == "curve":
            print(df.round(7).to_string(index=False))
        if key == "contrasts":
            print(
                df.query(
                    "metric == 'nll_decrease' and after == @last",
                    local_dict={"last": f"k{n}"},
                )
                .round(7)
                .to_string(index=False)
            )
    audit = dict(
        protocol=p4.PROTOCOL,
        protocol_sha256=digest(p4.SPLIT_INFO),
        bootstrap_draws=study.DRAWS,
        bootstrap_seed=study.RNG_SEED,
        val_logit_scaling=scales,
        coverage={ds.split: ds.coverage for ds in (val, test)},
        members=inputs,
    )
    (out / "inputs.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archived",
        action="store_true",
        help="Reproduce the original 012 cohort in curve/archived",
    )
    run(**vars(parser.parse_args()))
