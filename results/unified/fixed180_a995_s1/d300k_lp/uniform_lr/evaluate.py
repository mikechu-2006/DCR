"""Evaluate matched ChartHead refits on common pairs with val-fitted calibration."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_d_ext5_fixed180 import (
    EXTSETS,
    bootstrap_delta,
    fit_beta,
    fit_bt,
    metrics,
    rows_for,
    within_player_pairs,
)

POWERS = (1, 2, 4, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--native-scores", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=600)
    args = parser.parse_args()

    split_table = pd.read_parquet(args.split)
    native = pd.read_parquet(args.native_scores)
    exts = EXTSETS["ext5"]
    refit = {
        p: json.loads((args.runs / f"p{p}" / "metrics.json").read_text())[0]
        for p in POWERS
    }
    for p, row in refit.items():
        if row["power"] != p or row["lr"] != refit[1]["lr"]:
            raise ValueError(
                f"Run p={p} does not use the matched power and learning rate"
            )

    data = {}
    for part in ("val", "test"):
        charts = (
            native.loc[native.split == part, ["beatmap_id", "D", *exts]]
            .sort_values(
                "beatmap_id",
            )
            .rename(columns={"D": "native"})
        )
        for p in POWERS:
            scores = pd.read_parquet(args.runs / f"p{p}" / f"d_{part}_p{p}.parquet")
            charts = charts.merge(
                scores.rename(columns={"d": f"p{p}"}),
                on="beatmap_id",
                validate="1:1",
            )
        if len(charts) != int((native.split == part).sum()):
            raise ValueError(f"{part} chart coverage differs across arms")
        if not np.isfinite(charts.to_numpy()).all():
            raise ValueError(f"{part} contains non-finite chart scores")
        rows = rows_for(split_table, part, charts)
        data[part] = (charts, rows, within_player_pairs(rows))

    cv, rv, (iv, jv, yv, wv, pv) = data["val"]
    ct, rt, (it, jt, yt, wt, pt) = data["test"]
    loss_test = {}
    models = {}
    for name in ("native", *(f"p{p}" for p in POWERS)):
        cols = [name, *exts]
        xv, xt = cv[cols].to_numpy(), ct[cols].to_numpy()
        center, spread = xv.mean(0), xv.std(0)
        spread[spread == 0] = 1.0
        xv, xt = (xv - center) / spread, (xt - center) / spread
        ext_weights, _ = fit_bt(xv, iv, jv, yv, wv)

        models[name] = {}
        for kind, dv, dt in [
            ("D", xv[:, 0], xt[:, 0]),
            ("ext5", xv @ ext_weights, xt @ ext_weights),
        ]:
            beta = fit_beta(dv, iv, jv, yv, wv)
            val = metrics(dv, iv, jv, yv, wv, pv, beta)
            test = metrics(dt, it, jt, yt, wt, pt, beta)
            diff = dt[jt] - dt[it]
            test["sign_accuracy"] = float(np.mean((np.sign(diff) + 1) / 2 == yt))
            logits = beta * diff
            loss_test[name, kind] = np.logaddexp(0.0, logits) - yt * logits
            models[name][kind] = {"val": val, "test": test}
        print(
            name,
            models[name]["D"]["test"]["record"],
            models[name]["ext5"]["test"]["record"],
            flush=True,
        )

    accounts = rt.groupby("player_id", sort=False).player_id_base.first().to_numpy()[pt]
    group_by_chart = (
        pd.read_csv(args.meta, usecols=["beatmap_id", "beatmapset_id"])
        .drop_duplicates(
            "beatmap_id",
        )
        .set_index("beatmap_id")
        .beatmapset_id
    )
    group = ct.beatmap_id.map(group_by_chart).to_numpy()
    if not np.isfinite(group).all():
        raise ValueError("Some test charts have no mapset ID")

    paired = {}
    comparisons = [(f"p{p}", "p1") for p in POWERS[1:]]
    comparisons.append(("p4", "p2"))
    for model, baseline in comparisons:
        for kind in ("D", "ext5"):
            diff = loss_test[model, kind] - loss_test[baseline, kind]
            paired[f"{model} minus {baseline} ({kind})"] = {
                "delta": float(np.average(diff, weights=wt)),
                "ci95": bootstrap_delta(
                    accounts, group[it], group[jt], wt, diff, reps=args.reps
                ),
            }
    result = {
        "train_pairs": refit[1]["train_pairs"],
        "learning_rate": refit[1]["lr"],
        "selected_step": {p: refit[p]["best_step"] for p in POWERS},
        "val_charts": len(cv),
        "test_charts": len(ct),
        "val_rows": len(rv),
        "test_rows": len(rt),
        "val_pairs": len(yv),
        "test_pairs": len(yt),
        "models": models,
        "best_power_by_val_D": min(
            POWERS, key=lambda p: models[f"p{p}"]["D"]["val"]["record"]
        ),
        "paired_deltas": paired,
        "bootstrap": {
            "clusters": "account x mapset",
            "reps": args.reps,
            "seed": 20261201,
        },
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
