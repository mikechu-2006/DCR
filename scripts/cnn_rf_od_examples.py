"""Post-hoc difficulty diagnostics for the two largest mapset influences on the Dan interaction."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_od_interaction as compare  # noqa: E402

ROOT = compare.ROOT


def load_predictions(ds):
    rows = {}
    for seed in compare.rf.base.SEEDS:
        old = compare.rf.old.OUTPUT / "p2" / str(seed)
        dirs = dict(tempo=old/"base", tempo_od=old/"od_input", zero=ROOT/"od_control"/str(seed),
                    S=ROOT/str(seed)/"S"/"warm", head=ROOT/"od_head"/str(seed))
        for arm, folder in dirs.items():
            if arm == "head" and not (folder/"result.json").is_file():
                continue
            row = json.loads((folder/"result.json").read_text())
            file = folder / "val_scores.csv"
            if compare.rf.base.digest(file) != row["val_scores_sha256"] or row["seed"] != seed:
                raise ValueError(file)
            table = pd.read_csv(file, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
            d = ds.vector(table.score.to_dict())
            beta = row["dan"]["beta"]
            losses = ds.losses(d, beta)
            np.testing.assert_allclose(np.average(losses, weights=ds.weight), row["dan"]["nll"])
            rows.setdefault(arm, []).append((beta * (d[ds.ib] - d[ds.ia]), losses))
    return {a: v for a, v in rows.items() if len(v) == len(compare.rf.base.SEEDS)}


def head_sensitivity(ds, excluded, predictions):
    """Hold the two mapsets selected by the earlier input comparison fixed."""
    base = compare.rf.base
    _, families = base.validation_features(
        ds, pd.read_csv(ROOT / "0/S/warm/val_scores.csv", index_col="beatmap_id").loc[ds.ids, "n_frames"].to_numpy(),
        base.data.RUN_DIR / "val_features.csv")
    hit = np.isin(families, excluded)
    out = hit[ds.ia] | hit[ds.ib]
    masks = dict(all=np.ones(len(ds.y), dtype=bool), touches=out, without=~out)
    losses = {a: [loss for _, loss in predictions[a]] for a in ("S", "zero", "head")}
    diffs = {"head-"+a: np.subtract(losses["head"], losses[a]) for a in ("zero", "S")}
    return {k: compare.measure(ds, diffs, mask) for k, mask in masks.items()}


def main():
    base = compare.rf.base
    ds = compare.rf.target_set(base.validation_set(base.development_rows()), .965)
    selection = json.loads((ROOT/"od_interaction_matched.json").read_text())["readouts"]["dan"]
    charts = [row["beatmap_id"] for row in selection["influential_charts"]["interaction"][:2]]
    predictions = load_predictions(ds)
    output = {}
    for bid in charts:
        target = ds.pos[bid]
        keep = (ds.ia == target) | (ds.ib == target)
        w = ds.weight[keep]
        # y=1 indicates that the left chart was passed and the right chart failed.
        y = np.where(ds.ib[keep] == target, ds.y[keep], 1.-ds.y[keep])
        side = np.where(ds.ib[keep] == target, 1, -1)
        result = dict(pairs=int(keep.sum()), accounts=len(np.unique(ds.account[keep])),
                      share=float(w.sum()/ds.weight.sum()), observed_harder=float(np.average(y, weights=w)))
        pred = {}
        for arm, runs in predictions.items():
            for logits, losses in runs:
                t = logits[keep] * side
                np.testing.assert_allclose(np.logaddexp(0, t)-t*y, losses[keep])
                pred.setdefault(arm, []).append(dict(harder=float(np.average(expit(t), weights=w)),
                                                     nll=float(np.average(np.logaddexp(0, t)-t*y, weights=w))))
        result["predicted"] = {a: dict(harder=float(np.mean([v["harder"] for v in rows])),
                                      nll=float(np.mean([v["nll"] for v in rows])), by_seed=rows)
                               for a, rows in pred.items()}
        output[bid] = result
        print(bid, result["pairs"], result["accounts"], result["share"], result["observed_harder"])
        for k, s in result["predicted"].items():
            print(k, round(s["harder"], 5), round(s["nll"], 6), [round(i["harder"], 4) for i in s["by_seed"]])
    excluded = selection["posthoc_sets"][:2]
    sensitivity = head_sensitivity(ds, excluded, predictions) if "head" in predictions else None
    base.dump(ROOT/"od_examples.json", dict(split="val", target=.965, charts=output,
              posthoc_sets=excluded, head_sensitivity=sensitivity,
              notes=["Post-hoc, selected on the same data.", "Conditional on exactly one chart passing."]))


if __name__ == "__main__":
    main()
