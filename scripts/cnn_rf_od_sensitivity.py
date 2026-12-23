"""Validation-only reuse of measured OD slopes on the linear head. No refitting."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_od_head as head, cnn_rf_od_interaction as compare  # noqa: E402

base = compare.rf.base
ROOT = compare.ROOT


def table(path, ids):
    frame = pd.read_csv(path, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    return frame.loc[ids]


def replay(ds, points, row):
    losses = ds.losses(points, row["beta"])
    np.testing.assert_allclose(np.average(losses, weights=ds.weight), row["nll"], atol=1e-10)
    return losses


def main():
    val = base.validation_set(base.development_rows())
    datasets = dict(dan=compare.rf.target_set(val, .965), validation=val)
    source = ROOT / "od_intervention"
    info = json.loads((source / "summary.json").read_text())
    path = compare.rf.old.OD_TABLE
    if info["split"] != "val" or base.digest(path) != compare.rf.old.OD_DIGEST:
        raise ValueError("Expected validation interventions and the original OD table")
    od = table(path, val.ids).od.to_numpy()
    z = (od-info["scaler"]["mean"])/info["scaler"]["std"]
    lengths = table(ROOT / "0/S/warm/val_scores.csv", val.ids).n_frames.to_numpy()
    nps, _ = base.validation_features(val, lengths, base.data.RUN_DIR / "val_features.csv")
    outputs = {}
    for arm in ("S", "od_input"):
        slopes = []
        losses = {key: [] for key in datasets}
        for seed in base.SEEDS:
            ref = json.loads((ROOT / str(seed) / "S/warm/config.json").read_text())
            folder = head.OUTPUT / str(seed)
            trained = head.check_head(folder, ref)
            d = table(folder / "val_scores.csv", val.ids).score.to_numpy()
            key = f"{arm}_{seed}"
            record = info["results"][key]
            file = source / f"{key}.csv"
            if base.digest(file) != record["table_sha256"] or info["scaler"] != trained["scaler"]:
                raise ValueError("Mismatched intervention or OD scaling")
            t = table(file, val.ids)
            slope = (t.plus.to_numpy()-t.minus.to_numpy())/2
            if not np.isfinite(slope).all() or slope.mean() <= 0:
                raise ValueError("Invalid mean sensitivity")
            slopes.append(slope)
            # Both normalizers use validation inputs only. Preserve the mean head coefficient.
            ratio = slope/slope.mean()
            shared = pd.Series(ratio).groupby(od).transform("mean").to_numpy()
            transferred = d + trained["od_slope"] * z * (ratio-1)
            by_od = d + trained["od_slope"] * z * (shared-1)
            for name, ds in datasets.items():
                orig = replay(ds, d, trained[name])
                b = trained[name]["beta"]
                a = record[name]["actual"]
                real = replay(ds, t.real.to_numpy(), a)
                zero = replay(ds, t.zero.to_numpy(), record[name]["zero"])
                np.testing.assert_allclose(a["beta"], record[name]["zero"]["beta"])
                losses[name].append(dict(
                    head=orig, transfer=ds.losses(transferred, b), shared_by_od=ds.losses(by_od, b),
                    real=real, zero=zero, linearized=ds.losses(t.zero.to_numpy()+z*slope, a["beta"])))
        mean_slope = np.mean(slopes, axis=0)
        out = dict(quantiles=np.quantile(mean_slope, [.1, .5, .9]).tolist(),
                   nps_spearman=float(spearmanr(mean_slope, nps).statistic),
                   seed_spearman=spearmanr(np.stack(slopes).T).statistic.tolist())
        for name, ds in datasets.items():
            same = od[ds.ia] == od[ds.ib]
            masks = dict(all=np.ones_like(same), same=same, different=~same)
            values = {k: np.stack([r[k] for r in losses[name]]) for k in losses[name][0]}
            diffs = {f"{a}-{b}": values[a]-values[b] for a, b in (
                ("real", "zero"), ("linearized", "real"), ("transfer", "head"), ("transfer", "shared_by_od"))}
            means = {k: float(np.average(v.mean(0), weights=ds.weight)) for k, v in values.items()}
            out[name] = dict(means=means, groups={k: compare.measure(ds, diffs, mask) for k, mask in masks.items()})
            print(arm, name, means, out[name]["groups"]["all"]["transfer-head"])
        outputs[arm] = out
    base.dump(source / "sensitivity.json", dict(split="val", charts=len(val.ids), arms=outputs,
              notes=["Fixed beta per seed and model. The donor sees OD at z=-1 and +1.",
                     "Exploratory. Both slope normalizers use the unlabeled validation roster.",
                     "This transfers another model's predictions, not a trained local head."]))


if __name__ == "__main__":
    main()
