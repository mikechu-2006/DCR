"""Match archived chart scores and compare val-fitted stacks on fixed180 s1."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_d_ext5_fixed180 import bootstrap_delta, fit_beta, fit_bt, rows_for, within_player_pairs

SOURCES = {
    "native": "native_ext5",
    "window_bt_p1": "charthead_lp_refit_p1_ext5",
    "b3_gauss": "B3_mean_gauss_150k_ext5",
}
EXTERNAL = ["msd", "sunny", "log_n", "od", "log_len"]


def score_records(x, ia, ib, y, w, beta):
    diff = x[ib] - x[ia]
    z = beta * diff
    loss = np.logaddexp(0.0, z) - y * z
    sign = np.sign(diff) * 0.5 + 0.5
    return {
        "record_nll": float(np.average(loss, weights=w)),
        "pair_sign_accuracy": float(np.mean(sign == y)),
    }, loss


def paired_delta(diff, accounts, left_sets, right_sets, weights, reps):
    return {
        "delta": float(np.average(diff, weights=weights)),
        "ci95": bootstrap_delta(accounts, left_sets, right_sets, weights, diff, reps=reps),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--meta", type=Path, default=Path("data/processed/beatmap_meta_full.csv"))
    parser.add_argument("--lengths", type=Path, help="Optional chart frame counts at 100 Hz")
    parser.add_argument("--reps", type=int, default=1200)
    args = parser.parse_args()

    keys = ["split", "beatmap_id"]
    features = None
    for score, folder in SOURCES.items():
        source = args.results / folder / "scores_d_ext5.parquet"
        frame = pd.read_parquet(source).rename(columns={"D": score})
        if features is None:
            features = frame[keys + EXTERNAL + [score]]
        else:
            features = features.merge(frame[keys + [score]], on=keys, validate="1:1")
    assert np.isfinite(features[EXTERNAL + list(SOURCES)].to_numpy()).all()

    split_table = pd.read_parquet(args.split)
    data = {}
    for partition in ("val", "test"):
        charts = features.loc[features.split == partition].sort_values("beatmap_id")
        rows = rows_for(split_table, partition, charts)
        data[partition] = (charts, rows, within_player_pairs(rows))

    cv, rv, (iv, jv, yv, wv, _) = data["val"]
    ct, rt, (it, jt, yt, wt, player) = data["test"]
    mapset_by_chart = (
        pd.read_csv(args.meta, usecols=["beatmap_id", "beatmapset_id"])
        .drop_duplicates("beatmap_id")
        .set_index("beatmap_id").beatmapset_id
    )
    mapsets = ct.beatmap_id.map(mapset_by_chart).to_numpy()
    assert not pd.isna(mapsets).any()
    cols = EXTERNAL + list(SOURCES)
    center = cv[cols].mean()
    spread = cv[cols].std(ddof=0)
    assert (spread > 0).all()
    zv, zt = (cv[cols] - center) / spread, (ct[cols] - center) / spread
    models = {"ext5_only": EXTERNAL}
    for score in SOURCES:
        models[score] = [score]
        models[score + "_ext5"] = [score] + EXTERNAL
    models["p1_msd_sunny"] = ["window_bt_p1", "msd", "sunny"]
    models["p1_ext_without_logn"] = ["window_bt_p1", "msd", "sunny", "od", "log_len"]
    models["p1_ext_without_loglen"] = ["window_bt_p1", "msd", "sunny", "log_n", "od"]

    result = {
        "sources": SOURCES,
        "coverage": {
            "val_charts": len(cv), "test_charts": len(ct),
            "val_rows": len(rv), "test_rows": len(rt),
            "val_pairs": len(yv), "test_pairs": len(yt),
            "test_accounts": int(rt.player_id_base.nunique()),
            "test_mapsets": len(np.unique(mapsets)),
        },
        "models": {},
        "paired_test_deltas": {},
    }
    losses = {}
    for model, features in models.items():
        x_val, x_test = zv[features].to_numpy(), zt[features].to_numpy()
        weights = np.ones(1) if len(features) == 1 else fit_bt(x_val, iv, jv, yv, wv)[0]
        s_val, s_test = x_val @ weights, x_test @ weights
        beta = fit_beta(s_val, iv, jv, yv, wv)
        val_stats, _ = score_records(s_val, iv, jv, yv, wv, beta)
        test_stats, losses[model] = score_records(s_test, it, jt, yt, wt, beta)
        result["models"][model] = {
            "val": val_stats, "test": test_stats, "test_beta_1": score_records(
                s_test, it, jt, yt, wt, 1.0)[0],
            "beta": beta, "standardized_weights": dict(zip(features, weights)),
        }

    accounts = rt.groupby("player_id", sort=False).player_id_base.first().to_numpy()[player]
    result["bootstrap"] = {"clusters": "account x mapset", "reps": args.reps, "seed": 20261201}
    comparisons = [
        ("window_bt_p1", "native"),
        ("window_bt_p1_ext5", "native_ext5"),
        ("window_bt_p1_ext5", "ext5_only"),
        ("b3_gauss", "native"),
        ("b3_gauss_ext5", "native_ext5"),
        ("window_bt_p1_ext5", "p1_ext_without_logn"),
        ("window_bt_p1_ext5", "p1_ext_without_loglen"),
    ]
    for better, reference in comparisons:
        diff = losses[better] - losses[reference]
        result["paired_test_deltas"][f"{better} minus {reference}"] = paired_delta(
            diff, accounts, mapsets[it], mapsets[jt], wt, args.reps,
        )

    if args.lengths:
        native = result["models"]["native_ext5"]
        weights = pd.Series(native["standardized_weights"], dtype=float)
        transferred = zt[weights.index].copy()
        transferred["native"] = zt["window_bt_p1"]
        swapped_stats, swapped_loss = score_records(
            (transferred @ weights).to_numpy(), it, jt, yt, wt, native["beta"],
        )
        result["native_stack_with_p1_score"] = {
            "test": swapped_stats,
            "minus_native_ext5": paired_delta(
                swapped_loss - losses["native_ext5"], accounts, mapsets[it], mapsets[jt], wt, args.reps,
            ),
        }

        lengths = pd.read_parquet(args.lengths, columns=["beatmap_id", "n_frames"]).drop_duplicates()
        assert lengths.beatmap_id.is_unique
        test_frames = ct.beatmap_id.map(lengths.set_index("beatmap_id").n_frames).to_numpy(float)
        assert np.isfinite(test_frames).all() and (test_frames > 0).all()
        longer_chart_seconds = np.maximum(test_frames[it], test_frames[jt]) / 100.0
        by_length = {}
        for lower, upper in [(0, 128), (128, 256), (256, np.inf)]:
            mask = (longer_chart_seconds > lower) & (longer_chart_seconds <= upper)
            bucket = {
                "pairs": int(mask.sum()),
                "record_weight_fraction": float(wt[mask].sum() / wt.sum()),
            }
            for suffix in ("", "_ext5"):
                ref = "native" + suffix
                new = "window_bt_p1" + suffix
                delta = losses[new][mask] - losses[ref][mask]
                bucket[f"{new} minus {ref}"] = paired_delta(
                    delta, accounts[mask], mapsets[it][mask], mapsets[jt][mask], wt[mask], args.reps,
                )
            by_length[f"({lower}, {upper}] seconds"] = bucket
        result["by_longer_chart_duration"] = by_length

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
