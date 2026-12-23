"""Decompose SV35 three-seed averaging. Calibrate only on the complete validation set."""

from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_length as study  # noqa: E402
from scripts.cnn_sv35_fusion import fit  # noqa: E402

OUT = study.p4.RUN_DIR / "window" / "ensemble"


def loss(z, y):
    return np.logaddexp(0.0, z) - y * z


def correct(z, y):
    return ((np.sign(z) + 1) / 2 == y).astype(float)


def contrasts(z, y):
    """Jensen gap and a local quadratic diagnostic. The gap is independent of y."""
    bar = z.mean(0)
    gap = loss(z, y).mean(0) - loss(bar, y)
    p = expit(bar)
    kl = (np.logaddexp(0.0, z) - np.logaddexp(0.0, bar) - p * (z - bar)).mean(0)
    np.testing.assert_allclose(gap, kl, rtol=0.0, atol=1e-13)
    if gap.min() < -1e-13:
        raise ValueError("Negative gap for equal logit averaging")
    return gap, 0.5 * p * (1 - p) * z.var(axis=0)


def decompose(x, beta, fitted, y):
    """x contains uncalibrated chart-score differences for one model's seeds."""
    z = x * np.asarray(beta)[:, None]
    raw = x.mean(0)
    gap, approx = contrasts(z, y)
    final_z = raw * fitted
    losses = dict(
        single=loss(z, y).mean(0),
        logit_mean=loss(z.mean(0), y),
        common_slope=loss(raw * np.mean(beta), y),
        raw_mean=loss(final_z, y),
    )
    changes = dict(
        jensen=gap,
        quadratic=approx,
        reweight=losses["logit_mean"] - losses["common_slope"],
        rescale=losses["common_slope"] - losses["raw_mean"],
        gain=losses["single"] - losses["raw_mean"],
    )
    np.testing.assert_allclose(
        gap + changes["reweight"] + changes["rescale"],
        changes["gain"],
        rtol=0.0,
        atol=1e-13,
    )
    signs = np.sign(z)
    same = (signs == signs[0]).all(axis=0)
    metrics = dict(
        same=same,
        logit_variance=z.var(axis=0),
        single_acc=correct(z, y).mean(0),
        ensemble_acc=correct(final_z, y),
        brier_gain=((expit(z) - y) ** 2).mean(0) - (expit(final_z) - y) ** 2,
        prob_sd=expit(z).std(axis=0),
        flip_share=(signs != np.sign(final_z)).mean(axis=0),
        review_correct=(correct(final_z, y) - correct(z, y)).clip(0, 1).mean(0),
        review_incorrect=(correct(z, y) - correct(final_z, y)).clip(0, 1).mean(0),
    )
    return dict(**losses, **changes, **metrics), final_z


def avg(x, w):
    return float(np.average(x, weights=w))


def stats(ds, metrics, masks, arm):
    for name, m in masks.items():
        if not m.any():
            continue
        w = ds.weight[m]
        values = {k: avg(v[m], w) for k, v in metrics.items()}
        share = w.sum() / ds.weight.sum()
        yield dict(
            arm=arm,
            split=ds.split,
            group=name,
            pairs=int(m.sum()),
            share=share,
            net_contribution=share * values["gain"],
            jensen_contribution=share * values["jensen"],
            **values,
        )


def seed_models(val, v, t):
    """Enumerate all nonempty subsets, fitting one validation slope per mean."""
    if val.split != "val":
        raise ValueError("Calibration requires validation")
    models = {}
    for size in (1, 2, 3):
        for indices in combinations(study.SEEDS, size):
            x = np.mean(v[list(indices)], axis=0)
            # Match archived single-seed calibration and the fusion script exactly.
            if size == 1:
                slope = val.evaluate(dict(zip(val.ids, x, strict=True)))["beta"]
            else:
                slope = fit(val, [x])[0].item()
            models[indices] = (slope, x, t[list(indices)].mean(0))
    return models


def sensitivity(ds, family, values, pairs):
    ci = study.account_intervals(ds.account, ds.weight, values, pairs, study.DRAWS)
    loo = study.leave_family(family[ds.ia], family[ds.ib], ds.weight, values, pairs)
    result = {}
    for a, b in pairs:
        k = f"{a}-{b}"
        result[k] = dict(
            diff=avg(values[a] - values[b], ds.weight), ci=ci[k], loo=loo[k]
        )
    return result


def dcr_comparison(ds, h, d, masks):
    """The same equal-logit identity relative to the H60 ensemble alone."""
    lh, ld = loss(h, ds.y), loss(d, ds.y)
    jensen, _ = contrasts(np.stack([h, d]), ds.y)
    penalty = (ld - lh) / 2
    mixed = loss((h + d) / 2, ds.y)
    np.testing.assert_allclose(lh - mixed, jensen - penalty, atol=1e-13, rtol=0.0)
    records = []
    for k, m in masks.items():
        w = ds.weight[m]
        records.append(
            dict(
                group=k,
                share=w.sum() / ds.weight.sum(),
                H60x3=avg(lh[m], w),
                DCR=avg(ld[m], w),
                mixture=avg(mixed[m], w),
                jensen=avg(jensen[m], w),
                penalty=avg(penalty[m], w),
                gain_vs_H60x3=avg(lh[m] - mixed[m], w),
            )
        )
    return records


def paired_mix(ds, data, scales):
    """Balance the marginal model losses, changing only the partner assignment."""
    logits = {}
    component = {}
    for name, d in data["test"].items():
        scores = ds.vector(d)
        z = (scores[ds.ib] - scores[ds.ia]) * scales[name]
        logits[name] = z
        component[name] = avg(loss(z, ds.y), ds.weight)
    for s in study.SEEDS:
        a = f"H60_{s}"
        for arm in study.ARMS + study.REFERENCES:
            for t in study.SEEDS if arm in study.ARMS else (None,):
                b = f"{arm}_{t}" if t is not None else arm
                if b == a:
                    continue
                if t is not None:
                    src, dst = (data["endpoints"][k] for k in (a, b))
                    keys = ["schedule_sha256"]
                    if arm in ("H60", "R60"):
                        keys.extend(["warm_sha256", "attn_init_sha256"])
                    if any((src[k] == dst[k]) != (s == t) for k in keys):
                        raise ValueError(
                            f"Unexpected training provenance for {a} and {b}"
                        )
                h, other = logits[a], logits[b]
                lh, ld = component[a], component[b]
                mixed = avg(loss((h + other) / 2, ds.y), ds.weight)
                yield dict(
                    partner=arm,
                    pairing="fixed" if t is None else ("same" if t == s else "cross"),
                    left=a,
                    right=b,
                    single=lh,
                    other=ld,
                    mixed=mixed,
                    gain=lh - mixed,
                    penalty=(ld - lh) / 2,
                    jensen=(lh + ld) / 2 - mixed,
                    disagreement=avg(np.sign(h) != np.sign(other), ds.weight),
                    mse_logit=avg((h - other) ** 2, ds.weight),
                )


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    val, test = (study.p4.evaluation(p) for p in ("val", "test"))
    frames = study.p4.ChartCache().frames
    data, ref, hashes = study.load_scores(
        study.ROOT, study.ARMS, study.SEEDS, val, test, frames
    )
    published = json.loads((study.ROOT / "analysis/summary.json").read_text())["full"]
    pd.DataFrame(paired_mix(test, data, published["scales"])).to_csv(
        OUT / "paired.csv", index=False
    )
    meta = study.p4.chart_table().loc[test.ids]
    family = meta.beatmapset_id.to_numpy()
    masks = study.duration_masks(test, [frames[i] for i in test.ids])
    flandre = (family[test.ia] == 2342737) | (family[test.ib] == 2342737)
    exposed = meta.exposed.gt(0).to_numpy()
    either = exposed[test.ia] | exposed[test.ib]
    masks.update(
        with_2342737=flandre, without_2342737=~flandre, any_sv=either, no_sv=~either
    )
    rows, subsets, audit = [], [], {}
    for arm in ("H60", "M", "L", "XL", "R60"):
        v, t = (
            np.stack([ds.vector(data[ds.split][f"{arm}_{s}"]) for s in study.SEEDS])
            for ds in (val, test)
        )
        models = seed_models(val, v, t)
        beta = [models[(s,)][0] for s in study.SEEDS]
        three = models[study.SEEDS][0]
        for ds, ix in ((val, 1), (test, 2)):
            x = v if ix == 1 else t
            raw = x[:, ds.ib] - x[:, ds.ia]
            metrics, final_z = decompose(raw, beta, three, ds.y)
            subset_losses = {}
            for indices, model in models.items():
                slope, scores = model[0], model[ix]
                z = (scores[ds.ib] - scores[ds.ia]) * slope
                prob_loss = loss(z, ds.y)
                subset = "".join(map(str, indices))
                subsets.append(
                    dict(
                        arm=arm,
                        split=ds.split,
                        seeds=subset,
                        size=len(indices),
                        beta=slope,
                        nll=avg(prob_loss, ds.weight),
                        accuracy=avg(correct(z, ds.y), ds.weight),
                    )
                )
                subset_losses[subset] = prob_loss
            np.testing.assert_allclose(
                metrics["raw_mean"], subset_losses["012"], rtol=0.0, atol=1e-13
            )
            metrics["pair_mean"] = sum(subset_losses[k] for k in ("01", "02", "12")) / 3
            same = metrics["same"]
            groups = masks if ix == 2 else {"all": np.ones(len(ds.y), bool)}
            rows.extend(
                stats(ds, metrics, dict(**groups, agree=same, disagree=~same), arm)
            )
            if ix == 1:
                continue
            np.testing.assert_allclose(
                avg(metrics["single"], ds.weight),
                published["groups"]["all"]["nll"][arm],
                atol=1e-12,
                rtol=0.0,
            )
            values = {
                k: metrics[k]
                for k in (
                    "single",
                    "pair_mean",
                    "raw_mean",
                    "logit_mean",
                    "single_acc",
                    "ensemble_acc",
                )
            }
            pairs = [
                ("single", "raw_mean"),
                ("single", "pair_mean"),
                ("pair_mean", "raw_mean"),
                ("single", "logit_mean"),
                ("ensemble_acc", "single_acc"),
            ]
            if arm == "H60":
                values.update(subset_losses)
                pairs.extend((k, "raw_mean") for k in subset_losses if k != "012")
                d = test.vector(data["test"]["DCR"])
                dcr = (d[test.ib] - d[test.ia]) * ref["full"]["scales"]["DCR"]
                comparison = []
                for method, h in (
                    ("raw_mean", final_z),
                    ("logit_mean", (raw * np.asarray(beta)[:, None]).mean(0)),
                ):
                    values[f"{method}_dcr"] = loss((h + dcr) / 2, ds.y)
                    pairs.append((method, f"{method}_dcr"))
                    comparison.extend(
                        dict(method=method, **row)
                        for row in dcr_comparison(ds, h, dcr, masks)
                    )
                pd.DataFrame(comparison).to_csv(OUT / "dcr.csv", index=False)
            audit[arm] = sensitivity(ds, family, values, pairs)
            print(arm, audit[arm]["single-raw_mean"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "decomposition.csv", index=False)
    pd.DataFrame(subsets).to_csv(OUT / "subsets.csv", index=False)
    report = dict(
        protocol=study.p4.PROTOCOL,
        test=test.coverage,
        val=val.coverage,
        calibration="full val per subset, fixed across all test comparisons",
        hashes=hashes,
        bootstrap=dict(draws=study.DRAWS, seed=study.RNG_SEED),
        contrasts=audit,
    )
    (OUT / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(df.query("arm=='H60' and group in ['all','agree','disagree']").T.round(7))


if __name__ == "__main__":
    run()
