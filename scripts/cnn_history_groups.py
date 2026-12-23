"""Validation-only decomposition of matched record-NLL differences by chart pair."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data2vec_main.d2v_main.charts import parse_chart  # noqa: E402
from dcr.cnn_history_eval import ARMS, ROOT, EvalSet, _read_scores  # noqa: E402

REPORT = ROOT / "results/report"
HEADS = {
    "dcr_16": "unified/fixed180_a995_s1/d300k_lp/seed_sweep/random_s{}/d_val_uncapped.parquet",
    "dcr_60_selected": "fixed180_60s/runs250k/head_s{}/d_val_p2.parquet",
    "dcr_60_endpoint": "fixed180_60s/runs/head_s{}/d_val_p2.parquet",
    "frozen_16": "fixed180_60s/runs_ssl16/head_s{}/d_val_p2.parquet",
    "frozen_60": "fixed180_60s/runs_ssl60/head_s{}/d_val_p2.parquet",
}
REF = "dcr_16_s0"
CONTRASTS = [(a, ref) for ref in (REF, "dcr_16", "dcr_60_endpoint_s0") for a in "AE"]
CONTRASTS += [("A", "E"), ("C", "D"), ("C", "E"), ("E", "D")]


def validation_rows(path, nrows):
    # Published fixed-180 exports put validation first. Bound reading to this block.
    df = pd.read_csv(REPORT / path, nrows=nrows)
    if len(df) != nrows or not df.split.eq("val").all():
        raise ValueError(f"Unexpected validation block in {path}")
    return df


def references(val):
    table = validation_rows("chart_scores.csv", 1450).set_index("beatmap_id", verify_integrity=True)
    table = table.loc[val.ids, list(HEADS)]
    errors = {}
    for name, path in HEADS.items():
        heads = pd.concat([pd.read_parquet(ROOT / "results" / path.format(seed))
                           .set_index("beatmap_id", verify_integrity=True).d
                           for seed in range(5)], axis=1).loc[val.ids]
        if not np.isfinite(heads.to_numpy()).all():
            raise ValueError(f"Missing validation head in {name}")
        err = float((heads.mean(axis=1) - table[name]).abs().max())
        if err > 1e-6:
            raise ValueError(f"{name} published scores disagree with head mean by {err}")
        errors[name] = err
        table[name + "_s0"] = heads.iloc[:, 0]
    for name, first, second in (("dcr", "dcr_16", "dcr_60_selected"),
                                ("dcr_pooled_endpoint", "dcr_16", "dcr_60_endpoint"),
                                ("frozen_pooled", "frozen_16", "frozen_60")):
        pair = table[[first, second]]
        table[name] = np.sqrt((pair / pair.mean()).pow(2).mean(axis=1))
    return table, errors


def chart_features(bid, checksum, frames):
    path = ROOT / "data/osu_cache" / f"{bid}.osu"
    if hashlib.md5(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Chart checksum mismatch for {bid}")
    events, length = parse_chart.__wrapped__(str(path))
    if length != frames:
        raise ValueError(f"Frame count mismatch for {bid}")
    t = np.fromiter((e.t for e in events), dtype=int)
    density = len(t) * 100 / (length - t[0])
    peak = (np.searchsorted(t, t + 200) - np.arange(len(t))).max() / 2
    ln = sum(e.end is not None for e in events) / len(t)
    return dict(seconds=length / 100, nps=density, ln_fraction=ln, peak_to_mean=peak / density)


def compare(val, losses, mask):
    weight = val.weight[mask]
    share = float(weight.sum() / val.weight.sum())
    nll = {k: float(np.average(v[mask], weights=weight)) for k, v in losses.items()}
    delta = {f"{a}-{b}": nll[a] - nll[b] for a, b in CONTRASTS}
    return dict(pairs=int(mask.sum()), accounts=len(np.unique(val.account[mask])),
                weight=float(weight.sum()), share=share, nll=nll, delta=delta,
                contribution={k: v * share for k, v in delta.items()})


def decompose(val, losses, features):
    total = compare(val, losses, np.ones(len(val.y), dtype=bool))
    groups, categories = {}, {}
    names = ("both_low", "mixed", "both_high")
    for feature in features:
        cut = {"seconds": 120, "ln_fraction": 0.1}.get(feature, float(features[feature].median()))
        high = (features[feature].to_numpy() > cut).astype(int)
        categories[feature] = high[val.ia] + high[val.ib]
        bins = {name: compare(val, losses, categories[feature] == k) for k, name in enumerate(names)}
        if sum(b["pairs"] for b in bins.values()) != total["pairs"]:
            raise ValueError(f"Pair partition mismatch for {feature}")
        for key, value in total["delta"].items():
            summed = sum(b["contribution"][key] for b in bins.values())
            if not np.isclose(summed, value, atol=1e-12, rtol=0):
                raise ValueError(f"Decomposition mismatch for {feature} {key}")
        groups[feature] = dict(cut=cut, low_charts=int((high == 0).sum()),
                               high_charts=int(high.sum()), bins=bins)
    # Check whether the duration and LN patterns persist among high-density pairs.
    # Shares and contributions keep the full-validation denominator.
    dense = categories["nps"] == 2
    cross = {}
    for i, length in enumerate(names):
        for j, ln in enumerate(names):
            mask = dense & (categories["seconds"] == i) & (categories["ln_fraction"] == j)
            if mask.any():
                cross[f"seconds_{length}/ln_{ln}"] = compare(val, losses, mask)
    if sum(cell["pairs"] for cell in cross.values()) != dense.sum():
        raise ValueError("Incomplete density cross-tabulation")
    return total, groups, cross


def analyze(run_dir, seeds):
    if len(set(seeds)) != len(seeds):
        raise ValueError("Expected unique seeds")
    checksums = pd.read_csv(ROOT / "manifests/report_charts.csv.gz").set_index("beatmap_id").checksum
    rows = validation_rows("evaluation_records.csv.gz", 39367)
    val = EvalSet(rows[rows.beatmap_id.isin(checksums.index)], "val")
    if (len(val.ids), len(val.rows), len(val.y)) != (1450, 39351, 96098):
        raise ValueError("Unexpected validation coverage")
    table, errors = references(val)
    metrics, losses = {}, {}

    def calibrated(key, scores):
        metrics[key] = val.evaluate(scores)
        return val.losses(val.vector(scores), metrics[key]["beta"])

    for name in table:
        losses[name] = calibrated(name, table[name].to_dict())
    lengths = None
    for arm in ARMS:
        by_seed = []
        for seed in seeds:
            path = run_dir / str(seed) / "joint" / arm / "val_scores.csv"
            scores, frames = _read_scores(path, val)
            if lengths is not None and not np.array_equal(lengths, frames):
                raise ValueError(f"Inconsistent chart lengths in {path}")
            lengths = frames
            by_seed.append(calibrated(f"{arm}_s{seed}", scores))
        losses[arm] = np.mean(by_seed, axis=0)
    features = pd.DataFrame([chart_features(bid, checksums.at[bid], frames)
                             for bid, frames in zip(val.ids, lengths)])
    total, groups, cross = decompose(val, losses, features)
    return dict(split="val", seeds=seeds, reference=REF, coverage=val.coverage,
                max_head_mean_error=errors, calibrated=metrics, total=total, groups=groups,
                both_high_nps_cross=cross)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/cnn_history")
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = analyze(args.run_dir, args.seeds)
    suffix = "seed" if len(args.seeds) == 1 else "seeds"
    path = args.out or args.run_dir / f"groups_{suffix}{''.join(map(str, args.seeds))}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path, result["total"]["nll"])


if __name__ == "__main__":
    main()
