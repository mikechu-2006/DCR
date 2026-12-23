"""Paired decomposition of input OD at inference versus the remainder of retraining."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_od_interaction as groups, cnn_rf_od_intervene as replay  # noqa: E402

ROOT = replay.OUTPUT
base = groups.rf.base


def main():
    info = json.loads((ROOT / "summary.json").read_text())
    val = base.validation_set(base.development_rows())
    sets = dict(dan=groups.rf.target_set(val, .965), validation=val)
    old, new, lengths = groups.load_data(sets, base.SEEDS, matched=True)
    nps, families = base.validation_features(val, lengths, base.data.RUN_DIR / "val_features.csv")
    results = {}
    for name, ds in sets.items():
        results[name] = {}
        for arm in ("S", "od_input"):
            scores, sensitivity, replay_error, recalibrated = [], [], [], []
            for seed in base.SEEDS:
                if arm == "S":
                    folder = groups.ROOT / str(seed) / "S" / "warm"
                else:
                    folder = groups.rf.old.OUTPUT / "p2" / str(seed) / "od_input"
                row = json.loads((folder / "result.json").read_text())
                path = ROOT / f"{arm}_{seed}.csv"
                log = info["results"][f"{arm}_{seed}"]
                if (base.digest(path) != log["table_sha256"] or row["checkpoint_sha256"] != log["checkpoint_sha256"]
                        or info["scaler"] != row["scaler"]):
                    raise ValueError("Replayed chart files do not match training")
                table = pd.read_csv(path, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
                points = [ds.vector(table[k].to_dict()) for k in ("real", "zero", "minus", "plus")]
                slopes = (points[3] - points[2])/2
                sensitivity.append(dict(mean=float(slopes.mean()), positive=float((slopes > 0).mean()),
                                        quantiles=np.quantile(slopes, [.1, .5, .9]).tolist()))
                real, zero = [ds.losses(point, row[name]["beta"]) for point in points[:2]]
                scores.append(real - zero)
                # Is the penalty for an all-mean input simply a change in score scale?
                beta0 = ds.evaluate(table.zero.to_dict())["beta"]
                recalibrated.append(real - ds.losses(points[1], beta0))
                replay_error.append(abs(log[name]["replay_nll_diff"]))
            if max(replay_error) > 1e-5:
                raise ValueError("Investigate score replay before interpreting the decomposition")
            overall = (np.subtract(new[name]["S"], new[name]["zero_od"]) if arm == "S" else
                       np.subtract(old[name]["p2_od_input"], old[name]["p2_base"]))
            direct = np.stack(scores)
            refit = np.stack(recalibrated)
            diff = dict(total=overall, direct=direct, remainder=overall-direct,
                        direct_refit=refit, remainder_refit=overall-refit)
            high = base.group_masks(ds, lengths, nps)["both_long_high"]
            prior = np.isin(families, groups.PRIOR_SETS)
            masks = {**groups.rf.masks_for_od(ds, groups.rf.old.OD_TABLE),
                     "overall": np.ones(len(ds.y), dtype=bool), "long_high": high, "others": ~high,
                     "no_prior_sets": ~(prior[ds.ia] | prior[ds.ib])}
            groups_out = {k: groups.measure(ds, diff, mask) for k, mask in masks.items()}
            results[name][arm] = dict(groups=groups_out, slope=sensitivity, max_replay_nll_diff=max(replay_error))
            print(name, arm, [(k, round(groups_out["overall"][k]["mean"], 7)) for k in diff],
                  "replay", max(replay_error))
    base.dump(ROOT / "effects.json", dict(readouts=results,
              notes=["Direct = true OD minus training mean at fixed weights and beta.",
                     "Direct_refit additionally recalibrates beta for the all-mean prediction.",
                     "Remainder also includes separate beta calibration and possible input distribution shift.",
                     "Slope per SD is half the chart score difference at z=1 and z=-1."]))


if __name__ == "__main__":
    main()
