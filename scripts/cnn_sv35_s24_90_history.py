"""Historical V/L vs Old50/Old90 only. Replicate archived saturation metrics and pair the two gaps."""

from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_eval as old, cnn_sv35_length as length


def main():
    frames = old.p4.ChartCache().frames
    families = old.p4.chart_table().beatmapset_id
    out = {}
    for mode, dan in old.budget.MODES.items():
        for split, name in [("val", "val_fit.json"), ("test", "heldout.json")]:
            ds = old.p4.evaluation(split, dan=dan)
            models, _ = old.load(ds, frames)
            v, _ = old.ev.load_scores(ds, frames, ["V"])
            models["V3"] = v["V"]
            scores = {a: models[a]["ensemble"] for a in ("V3", "Old50", "L", "Old90")}
            if split == "val":
                vals, fit, _ = old.budget.validate(
                    ds, families.loc[ds.ids].to_numpy(), scores
                )
            else:
                vals = {}
                for a, z in scores.items():
                    row = old.budget.losses(old.ev.oriented(ds, z), ds.y, fit[a])
                    vals.update({f"{a}.{k}": v for k, v in row.items()})
            ref = old.read(old.OUT / name)["modes"][mode]["members"]["ensemble"][
                "means"
            ]
            vref = old.read(old.target.OUT / name)["modes"][mode]["groups"]["all"][
                "metrics"
            ]
            fields = {}
            pairs = []
            for k in ("sat", "acc"):
                for a in scores:
                    key = f"{a}.{k}"
                    fields[key] = vals[key]
                    np.testing.assert_allclose(
                        np.average(vals[key], weights=ds.weight),
                        (vref if a == "V3" else ref)[key],
                        rtol=0,
                        atol=1e-9,
                    )
                for prefix, a, b in [("50", "V3", "Old50"), ("90", "L", "Old90")]:
                    fields[f"{prefix}.{k}"] = fields[f"{a}.{k}"] - fields[f"{b}.{k}"]
                    pairs.append((f"{a}.{k}", f"{b}.{k}"))
                pairs.append((f"90.{k}", f"50.{k}"))
            res = dict(
                means={
                    k: float(np.average(v, weights=ds.weight))
                    for k, v in fields.items()
                },
                account95=length.account_intervals(
                    ds.account, ds.weight, fields, pairs, 2000
                ),
            )
            out[mode + "." + split] = res
            print(mode, split, res, flush=True)
    old.ev.write(old.p4.RUN_DIR / "gap_order/S24/to90/history.json", out)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
