"""Check the archived validation gaps after changing only the chart readout."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_history_groups as groups  # noqa: E402


def analyze(root):
    checksums = pd.read_csv(groups.ROOT / "manifests/report_charts.csv.gz").set_index("beatmap_id").checksum
    rows = groups.validation_rows("evaluation_records.csv.gz", 39367)
    val = groups.EvalSet(rows[rows.beatmap_id.isin(checksums.index)], "val")
    if val.coverage["pairs"] != 96098 or len(val.ids) != 1450:
        raise ValueError("Expected archived validation split")
    table, _ = groups.references(val)
    _, lengths = groups._read_scores(root / "0/joint/A/val_scores.csv", val)
    features = pd.DataFrame([groups.chart_features(bid, checksums.at[bid], frames)
                             for bid, frames in zip(val.ids, lengths)])
    high = (features.nps > features.nps.median()).to_numpy()
    long = (features.seconds > 120).to_numpy()
    masks = {"overall": np.ones(len(val.y), dtype=bool)}
    for name, cond in (("length", long), ("density", high)):
        for t, label in enumerate(("low", "mixed", "high")):
            masks[f"{name}_{label}"] = cond[val.ia].astype(int) + cond[val.ib] == t
    for duration in ("low", "mixed", "high"):
        for density in ("low", "mixed", "high"):
            masks[f"{duration}_{density}"] = masks[f"length_{duration}"] & masks[f"density_{density}"]

    def calibrated(series):
        scores = series.to_dict()
        return val.losses(val.vector(scores), val.evaluate(scores)["beta"])

    losses = {"T16": np.array([calibrated(table[groups.REF])]),
              "T60": np.array([calibrated(table["dcr_60_endpoint_s0"])])}
    for arm in ("A", "E"):
        snapshots = [pd.read_csv(root / f"explore/pool_cpu/{s}/joint/{arm}.csv")
                     .set_index("beatmap_id", verify_integrity=True) for s in range(3)]
        for col, a in (("original", "01"), ("p2_0.2", "02")):
            losses[f"{arm}{a}"] = np.stack([calibrated(frame[col]) for frame in snapshots])
    comparisons = (("E01", "T16"), ("E02", "T16"), ("E02", "T60"), ("T60", "T16"),
                   ("E02", "E01"), ("A02", "T16"), ("E02", "A02"))
    results = {}
    for name, mask in masks.items():
        w = val.weight[mask]
        if not w.size:
            continue
        by_seed = {k: np.average(v[:, mask], weights=w, axis=1) for k, v in losses.items()}
        gaps = {f"{a}-{b}": by_seed[a] - by_seed[b] for a, b in comparisons}
        results[name] = dict(pairs=int(mask.sum()), share=float(w.sum()/val.weight.sum()),
                             nll={k: v.tolist() for k, v in by_seed.items()},
                             delta={k: float(v.mean()) for k, v in gaps.items()})
    mixed = masks["density_mixed"]
    # y=1 means the first chart had lower loss. Ties never count as strictly worse.
    low_worse = np.where(high[val.ia], val.y == 1, val.y == 0)
    return dict(split="legacy_val", nps_cut=float(features.nps.median()),
                lower_density_lower_acc=float(np.average(low_worse[mixed], weights=val.weight[mixed])),
                groups=results)


if __name__ == "__main__":
    root = groups.ROOT / "runs/cnn_history"
    report = analyze(root)
    print(json.dumps(report, indent=2, allow_nan=False))
