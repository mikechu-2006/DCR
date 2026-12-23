"""Refit the validation calibration after excluding each complete seed pair."""

from pathlib import Path
import sys
import itertools

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_residual90_eval as report

ev = report.ev


def main():
    ev.KINDS = ("floor",)
    frames = ev.p4.ChartCache().frames
    root = report.ROOT
    full = report.read(root / "validation.budget.json")
    result = {}
    for mode in ("full", "dan"):
        ds = ev.p4.evaluation("val", dan=mode == "dan")
        family = ev.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
        folds = list(ev.link.cv.make_folds(ds, family, "family"))
        table = result[mode] = {}
        for arm in report.ARMS:
            raw = np.stack(
                [
                    ev.read_scores(
                        report.path(arm, i, "budget") / "val_scores.csv", ds, frames
                    )
                    for i in report.SEEDS
                ]
            )
            for ids in [report.SEEDS, *itertools.combinations(report.SEEDS, 2)]:
                scores = raw[list(ids)].mean(axis=0)
                losses, _ = ev.crossfit(ds, folds, *scores)
                row = {
                    k: float(np.average(losses[field], weights=ds.weight))
                    for k, field in [("nll", "floor"), ("acc", "acc")]
                }
                if len(ids) == 3:
                    for k, v in row.items():
                        np.testing.assert_allclose(
                            v,
                            full[mode]["groups"]["all"]["metrics"][
                                arm + ".ensemble." + k
                            ],
                            atol=1e-10,
                            rtol=0,
                        )
                table.setdefault("".join(map(str, ids)), {})[arm] = row
        for ids, ms in table.items():
            print(
                mode,
                ids,
                {a: round(m["nll"], 7) for a, m in ms.items()},
                round(ms["Residual"]["nll"] - ms["Confidence"]["nll"], 7),
            )
    ev.train.dump(root / "validation.subset.json", result)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
