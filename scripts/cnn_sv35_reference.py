"""Frozen 16s+60s DCR and Sunny for the P4/SV35 length experiment.

DCR keeps both 300k endpoints, the five-head branch means and the *original*
fixed180 RMS scale constants. Refit only the final scalar on SV35 survivors of
its own old validation split. For Sunny use P4/SV35 validation. Separate
filtering, pair reweighting, and scale changes against the report baseline.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_data as history, cnn_p4 as p4  # noqa: E402
from dcr.cnn_history_eval import EvalSet, validation_set  # noqa: E402
from scripts.cnn_history_make_p4 import HASHES, sha  # noqa: E402
from scripts.cnn_length_reference import reference  # noqa: E402
from scripts.cnn_make_p4_sv35 import scan  # noqa: E402
from scripts.master_table_fixed180 import pairs  # noqa: E402

DEST = p4.RUN_DIR / "length/reference"
SIGNALS = ROOT / "data/processed/rank_signals_1k.parquet"
REPORT = ROOT / "results/report/chart_scores.csv"
MODELS = ("DCR", "Sunny")


def sources():
    for path, digest in HASHES.items():
        if sha(path) != digest:
            raise ValueError(f"Unexpected source revision: {path}")
    records = history.load_records(history.LEGACY_SPLIT)
    val, test = validation_set(records, legacy=True), EvalSet(records, "test")
    rv, rt, audit = reference(val, test.ids)
    dcr = pd.concat([rv.DCR, rt.DCR], verify_integrity=True)
    sunny = (
        pd.read_parquet(SIGNALS, columns=["beatmap_id", "sunny_star"])
        .drop_duplicates("beatmap_id")
        .set_index("beatmap_id")
        .sunny_star.rename("Sunny")
    )
    scores = pd.concat([dcr, sunny], axis=1)
    export = pd.read_csv(REPORT, usecols=["beatmap_id", "sunny"]).set_index(
        "beatmap_id"
    )
    np.testing.assert_allclose(
        export.sunny, scores.loc[export.index, "Sunny"], rtol=0, atol=1e-12
    )
    # Some charts from original validation have no records in parent P4.
    # Recompute their SV exposure on the MD5-checked chart revision.
    kept = p4.chart_table()
    table = pd.read_csv(p4.CHARTS, index_col="beatmap_id")
    missing = val.rows.loc[~val.rows.beatmap_id.isin(table.index)]
    extra = scan(missing, workers=2)
    decisions = pd.concat([table, extra], verify_integrity=True).loc[val.ids].copy()
    decisions["rescanned"] = decisions.index.isin(extra.index)
    if not decisions.excluded.equals(100 * decisions.exposed >= 35 * decisions.notes):
        raise ValueError("SV35 decisions differ from the protocol")
    decisions.to_csv(DEST / "dcr_val_sv35.csv")
    ids = decisions.index[~decisions.excluded]
    dcr_val = EvalSet(val.rows[val.rows.beatmap_id.isin(ids)], "val")
    new_val = kept.index[kept.split == "val"]
    seen = records.loc[records.split == "train", "beatmap_id"].unique()
    audit.update(
        sunny_sha256=sha(SIGNALS),
        report_sha256=sha(REPORT),
        sv35_sha256=sha(p4.CHARTS),
        rescanned_legacy_val_charts=len(extra),
        excluded_rescanned=int(extra.excluded.sum()),
        excluded_legacy_val=int(decisions.excluded.sum()),
        p4_val_charts_in_dcr_train=len(new_val.intersection(seen)),
        p4_val_charts=len(new_val),
    )
    return val, dcr_val, test, scores, audit


def legacy_mode(ds, dan):
    """Apply the same binary test and EvalSet beta estimator as p4.evaluation."""
    if not dan:
        return ds
    from copy import copy

    failed = ds.rows.loss.to_numpy(dtype=np.float64) > np.log1p(-0.965)
    binary = pairs(ds.rows.assign(loss=failed.astype(np.int8)), ds.pos)
    keep = binary["y"] != 0.5
    np.testing.assert_array_equal(binary["ia"], ds.ia)
    np.testing.assert_array_equal(binary["ib"], ds.ib)
    np.testing.assert_array_equal(binary["y"][keep], ds.y[keep])
    out = copy(ds)
    out.ia, out.ib, out.y, out.weight = (
        x[keep] for x in (ds.ia, ds.ib, ds.y, ds.weight)
    )
    out.account = ds.account[keep]
    return out


def groups(ds, frames):
    bins = np.digitize([frames[i] for i in ds.ids], [12000, 24000], right=True)
    lo, hi = np.minimum(bins[ds.ia], bins[ds.ib]), np.maximum(bins[ds.ia], bins[ds.ib])
    yield "all", np.ones(len(lo), dtype=bool)
    for i, a in enumerate("SML"):
        for j, b in enumerate("SML"):
            if j >= i:
                yield a + b, (lo == i) & (hi == j)


def summary(ds, scores, beta, mask):
    w = ds.weight[mask]
    out = dict(pairs=int(mask.sum()), weight=float(w.sum()), nll={})
    for name in MODELS:
        x = scores.loc[ds.ids, name].to_numpy()
        out["nll"][name] = float(np.average(ds.losses(x, beta[name])[mask], weights=w))
    out["gap"] = out["nll"]["Sunny"] - out["nll"]["DCR"]
    return out


def evaluate(val, dcr_val, old, scores, frames, dan):
    new = p4.evaluation("test", dan=dan)
    sunny_val = p4.evaluation("val", dan=dan)
    old, val, dcr_val = (legacy_mode(ds, dan) for ds in (old, val, dcr_val))
    # Every remaining test record, including historical ties and singletons,
    # must be an exact ordered subset before reconstructing each player's pairs.
    pd.testing.assert_frame_equal(
        old.rows.loc[old.rows.beatmap_id.isin(new.ids)].reset_index(drop=True),
        new.rows[old.rows.columns].astype({"loss": float}).reset_index(drop=True),
        check_exact=True,
    )
    sets = {"DCR": dcr_val, "Sunny": sunny_val}
    validation = {
        k: ds.evaluate(scores.loc[ds.ids, k].to_dict()) for k, ds in sets.items()
    }
    beta = {k: validation[k]["beta"] for k in MODELS}
    original = {
        k: val.evaluate(scores.loc[val.ids, k].to_dict())["beta"] for k in MODELS
    }
    matched = {
        k: dcr_val.evaluate(scores.loc[dcr_val.ids, k].to_dict())["beta"]
        for k in MODELS
    }
    test = {
        k: new.evaluate(scores.loc[new.ids, k].to_dict(), beta=beta[k]) for k in MODELS
    }
    kept = np.isin(old.ids, new.ids)
    survivors = kept[old.ia] & kept[old.ib]
    if survivors.sum() != len(new.y):
        raise ValueError("Expected identical surviving pairs after SV35 filtering")
    comparison = {}
    new_masks = dict(groups(new, frames))
    for group, mask in groups(old, frames):
        use = new_masks[group]
        if (mask & survivors).sum() != use.sum():
            raise ValueError(f"Length bin mismatch: {group}")
        comparison[group] = {
            "original": summary(old, scores, original, mask),
            "excluded": summary(old, scores, original, mask & ~survivors),
            "kept": summary(old, scores, original, mask & survivors),
            "reweighted": summary(new, scores, original, use),
            "both_legacy_sv35": summary(new, scores, matched, use),
            "current": summary(new, scores, beta, use),
        }
    if not dan:
        baseline = comparison["all"]["original"]["nll"]
        np.testing.assert_allclose(
            baseline["DCR"], 0.5267284758661923, atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(baseline["Sunny"], 0.5863, atol=5e-5, rtol=0)
    return dict(
        scales=beta,
        original_scales=original,
        both_legacy_sv35_scales=matched,
        validation_pairs={k: len(ds.y) for k, ds in sets.items()},
        validation=validation,
        test=test,
        comparison=comparison,
    )


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    val, dcr_val, test, scores, audit = sources()
    frames = history.ChartCache(history.CACHE_DIR).frames
    if not set(test.ids).issubset(frames):
        raise ValueError("Missing parent chart length")
    outputs = {
        "scores.csv": (
            sorted(p4.load_records("test").beatmap_id.unique()),
            "test",
            list(MODELS),
        ),
        "val_sunny.csv": (
            sorted(p4.load_records("val").beatmap_id.unique()),
            "val",
            ["Sunny"],
        ),
        "val_dcr.csv": (dcr_val.ids, "legacy_val_sv35", ["DCR"]),
    }
    audit["outputs"] = {}
    for file, (ids, split, cols) in outputs.items():
        table = scores.loc[ids, cols].copy()
        if not np.isfinite(table.to_numpy()).all():
            raise ValueError(f"Missing {file} scores")
        table.insert(0, "split", split)
        table.to_csv(DEST / file, index_label="beatmap_id")
        audit["outputs"][file] = sha(DEST / file)
    report = dict(
        protocol=p4.PROTOCOL,
        calibration={"DCR": "fixed180 val after SV35", "Sunny": "P4/SV35 val"},
        comparison_order=[
            "original: full parent test, legacy validation slopes",
            "excluded: parent pairs with at least one excluded chart, old weights/slopes",
            "kept: surviving parent pairs, old weights/slopes",
            "reweighted: SV35 test, old slopes",
            "both_legacy_sv35: SV35 test, both slopes from filtered legacy val",
            "current: SV35 test, DCR filtered legacy val, Sunny filtered P4 val",
        ],
        audit=audit,
    )
    for mode in ("full", "dan"):
        result = evaluate(val, dcr_val, test, scores, frames, mode == "dan")
        report[mode] = result
        print(mode, result["test"], result["comparison"]["all"], flush=True)
    (DEST / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
