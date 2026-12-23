"""Post-hoc SV35 full-pair complementarity checks using archived chart scores.

Global nonnegative BT slopes fit on val are frozen across test duration groups.
The separate test-fitted table is an optimistic diagnostic with no predictive
claim. DCR saw most P4 val charts in training, so its only non-oracle blend is a
fixed average of independently calibrated logits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_length as study  # noqa: E402

PARTNERS = ("M", "L", "XL", "R60", "Sunny")
GROUPS = (
    "all",
    *study.CELLS,
    "any_short",
    "both_long",
    "zero",
    "exposed",
    "both_long_zero",
    "both_long_exposed",
    "LL_zero",
    "LL_exposed",
)


def fit(ds, scores, *, optimistic=False):
    """One slope per raw chart score, with KKT check at the boundary."""
    if ds.split != ("test" if optimistic else "val"):
        raise ValueError("Test fitting requires explicit optimistic mode")
    x = np.stack([s[ds.ib] - s[ds.ia] for s in scores])
    w = ds.weight / ds.weight.sum()

    def loss(beta):
        z = beta @ x
        return w @ (np.logaddexp(0.0, z) - ds.y * z), x @ (w * (expit(z) - ds.y))

    n = len(scores)
    opt = minimize(
        loss,
        np.full(n, 1 / n),
        jac=True,
        bounds=[(0.0, None)] * n,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 2e-8, "maxls": 60},
    )
    residual = np.where(opt.x > 0, np.abs(opt.jac), np.maximum(-opt.jac, 0))
    if not opt.success or residual.max() > 1e-7 or not np.isfinite(opt.fun):
        raise ValueError(opt)
    return opt.x, float(opt.fun)


def vectors(ds, data):
    result = {name: ds.vector(d) for name, d in data.items()}
    for arm in study.ARMS:
        result[arm] = np.mean([result[f"{arm}_{i}"] for i in study.SEEDS], axis=0)
    for i in study.SEEDS:
        result[f"rest_{i}"] = np.mean(
            [result[f"H60_{j}"] for j in study.SEEDS if i != j], axis=0
        )
    return result


def evaluate(val, test, data, masks, *, optimistic=False):
    """Evaluate H60 seed averages, additions and fixed-size seed substitutions."""
    ds = test if optimistic else val
    x = vectors(ds, data[ds.split])
    y = vectors(test, data["test"])
    fits = []

    def score(model, features, held=None):
        coef, obj = fit(ds, [x[k] for k in features], optimistic=optimistic)
        pred = coef @ np.stack([y[k] for k in features])
        losses = test.losses(pred, 1.0)
        nll = np.average(losses, weights=test.weight)
        if optimistic:
            np.testing.assert_allclose(nll, obj, atol=1e-12, rtol=0)
        fits.append(
            dict(
                model=model,
                held=held,
                features=features,
                coef=coef.tolist(),
                fitted_nll=obj,
                test_nll=float(nll),
            )
        )
        return losses

    base = "H60x3"
    results = {base: score(base, ["H60"])}
    for name in PARTNERS + (("DCR",) if optimistic else ()):
        results["add_" + name] = score("add_" + name, ["H60", name])
        if fits[-1]["fitted_nll"] > fits[0]["fitted_nll"] + 1e-10:
            raise ValueError("Fit is worse than its nested baseline")
    if not optimistic:
        # Compare the mean NLL of three single models with the NLL of their mean score.
        results["single"] = np.mean(
            [score("single", [f"H60_{i}"], i) for i in study.SEEDS], axis=0
        )
        # Same model count and same two fitted slopes. For each i, use the other
        # two H60 seeds and supply the third model from seed i of the given arm.
        for name in ("H60", *PARTNERS):
            label = "third_" + name
            results[label] = np.mean(
                [
                    score(
                        label,
                        [f"rest_{i}", name if name == "Sunny" else f"{name}_{i}"],
                        i,
                    )
                    for i in study.SEEDS
                ],
                axis=0,
            )

    rows = []
    pairs = [
        (k, "third_H60" if k.startswith("third_") else base)
        for k in results
        if k not in (base, "third_H60")
    ]
    for group in GROUPS:
        m = masks[group]
        w = test.weight[m]
        values = {k: v[m] for k, v in results.items()}
        nll = {k: float(np.average(v, weights=w)) for k, v in values.items()}
        ci = (
            {}
            if optimistic
            else study.account_intervals(test.account[m], w, values, pairs, study.DRAWS)
        )
        for name, value in nll.items():
            control = "third_H60" if name.startswith("third_") else base
            low, high = ci.get(f"{name}-{control}", (None, None))
            rows.append(
                dict(
                    group=group,
                    model=name,
                    control=control,
                    pairs=int(m.sum()),
                    share=float(w.sum() / test.weight.sum()),
                    nll=value,
                    delta=value - nll[control],
                    ci_low=low,
                    ci_high=high,
                )
            )
    table = pd.DataFrame(rows)
    cells = table[table.group.isin(study.CELLS)]
    np.testing.assert_allclose(
        cells.assign(part=cells.share * cells.nll).groupby("model").part.sum(),
        table.query("group == 'all'").set_index("model").nll.sort_index(),
        atol=1e-12,
        rtol=0,
    )
    return table, fits


def dcr_check(test, data, masks, summary, ref, folder):
    """Logit-average check and leave-one-family-out sensitivity, no refits."""
    scores = vectors(test, data["test"])
    family = study.p4.chart_table().loc[test.ids].beatmapset_id.to_numpy()
    left, right = family[test.ia], family[test.ib]
    outside = (left != 2342737) & (right != 2342737)
    records = []
    for mode in ("val_fit", "optimistic_test_fit"):
        fit_rows = {r["model"]: r for r in summary[mode]}
        (beta,) = fit_rows["H60x3"]["coef"]
        if mode == "val_fit":
            a, b = beta / 2, ref["full"]["scales"]["DCR"] / 2
            kind = "fixed_half"
        else:
            a, b = fit_rows["add_DCR"]["coef"]
            kind = mode
        loss = dict(
            base=test.losses(scores["H60"], beta),
            combined=test.losses(a * scores["H60"] + b * scores["DCR"], 1.0),
        )
        np.testing.assert_allclose(
            np.average(loss["base"], weights=test.weight),
            fit_rows["H60x3"]["test_nll"],
            atol=1e-12,
            rtol=0,
        )
        if kind != "fixed_half":
            np.testing.assert_allclose(
                np.average(loss["combined"], weights=test.weight),
                fit_rows["add_DCR"]["test_nll"],
                atol=1e-12,
                rtol=0,
            )
        for group in GROUPS:
            m = masks[group]
            vals = {k: v[m] for k, v in loss.items()}
            w = test.weight[m]
            contrast = [("combined", "base")]
            loo = study.leave_family(left[m], right[m], w, vals, contrast)[
                "combined-base"
            ]
            use = m & outside
            delta = loss["combined"] - loss["base"]
            ci = (
                study.account_intervals(
                    test.account[m], w, vals, contrast, study.DRAWS
                )["combined-base"]
                if kind == "fixed_half"
                else [None, None]
            )
            records.append(
                dict(
                    mode=kind,
                    group=group,
                    pairs=int(m.sum()),
                    h_beta=beta,
                    mix_h_coef=a,
                    mix_dcr_coef=b,
                    H60x3=np.average(vals["base"], weights=w),
                    combined=np.average(vals["combined"], weights=w),
                    delta=np.average(delta[m], weights=w),
                    ci_low=ci[0],
                    ci_high=ci[1],
                    without_2342737=np.average(delta[use], weights=test.weight[use]),
                    **loo,
                )
            )
    table = pd.DataFrame(records)
    table.to_csv(folder / "dcr.csv", index=False)
    print(
        table.query("group in ['all','LL','any_short','both_long']")
        .round(7)
        .to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dcr-check-only",
        action="store_true",
        help="Read previously saved slopes without fitting",
    )
    args = parser.parse_args()
    root = study.ROOT
    folder = root / "fusion"
    folder.mkdir(parents=True, exist_ok=True)
    val, test = (study.p4.evaluation(k) for k in ("val", "test"))
    frames = study.p4.ChartCache().frames
    masks = study.duration_masks(test, [frames[i] for i in test.ids])
    # Keep every pair. Partition by whether the SV35 criterion detected any
    # exposed onset in either chart to localize apparent DCR complementarity.
    clean = study.p4.chart_table().loc[test.ids].exposed.eq(0).to_numpy()
    masks["zero"] = clean[test.ia] & clean[test.ib]
    masks["exposed"] = ~masks["zero"]
    for name in ("both_long", "LL"):
        for tag in ("zero", "exposed"):
            masks[name + "_" + tag] = masks[name] & masks[tag]
    data, ref, hashes = study.load_scores(
        root, study.ARMS, study.SEEDS, val, test, frames
    )
    sunny = root / "reference" / "val_sunny.csv"
    digest = hashlib.sha256(sunny.read_bytes()).hexdigest()
    if digest != ref["audit"]["outputs"][sunny.name]:
        raise ValueError("Sunny score hash mismatch")
    hashes[str(sunny.relative_to(root))] = digest
    data["val"]["Sunny"] = (
        pd.read_csv(sunny, float_precision="round_trip")
        .set_index("beatmap_id", verify_integrity=True)
        .Sunny.to_dict()
    )
    summary = dict(
        protocol=study.p4.PROTOCOL,
        pairs=len(test.y),
        hashes=hashes,
        features="arm names are raw means of three chart scores, rest_i excludes seed i",
        add="NLL of fitted sum of H60 and partner. Compare against calibrated H60 mean",
        third="mean NLL across three substitutions. Compare with third_H60",
        intervals="paired bootstrap of base accounts with fixed predictions and chart pool",
        draws=study.DRAWS,
        seed=study.RNG_SEED,
    )
    if args.dcr_check_only:
        prior = json.loads((folder / "fits.json").read_text())
        if prior["hashes"] != hashes or prior["protocol"] != study.p4.PROTOCOL:
            raise ValueError("Need the same saved predictions and protocol")
        return dcr_check(test, data, masks, prior, ref, folder)
    for optimistic in (False, True):
        mode = "optimistic_test_fit" if optimistic else "val_fit"
        table, summary[mode] = evaluate(val, test, data, masks, optimistic=optimistic)
        if not optimistic:
            single = table.query("group == 'all' and model == 'single'").nll.item()
            old = json.loads((root / "analysis/summary.json").read_text())
            np.testing.assert_allclose(
                single, old["full"]["groups"]["all"]["nll"]["H60"], atol=1e-7, rtol=0
            )
        table.to_csv(folder / f"{mode}.csv", index=False)
        print(
            mode,
            table.query("group == 'all'").round(7).to_string(index=False),
            sep="\n",
            flush=True,
        )
    (folder / "fits.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    dcr_check(test, data, masks, summary, ref, folder)


if __name__ == "__main__":
    main()
