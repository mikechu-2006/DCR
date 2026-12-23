"""Leave one seed out or substitute the historical A4500 baseline for seed 2."""

import itertools
import os
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_s24_eval as s


def main():
    os.umask(0o077)
    ev = s.ev
    ev.KINDS = ("floor",)
    frames = ev.p4.ChartCache().frames
    rep = ev.ROOT / "replica84"
    folder = rep / "D/bt/2"
    cfg = ev.job.read(folder / "config.json")
    assert ev.job.check(folder, cfg)
    assert (
        cfg["plan"]
        == ev.job.read(s.folder("base", 2, "extension") / "config.json")["plan"]
    )
    r = ev.job.read(s.ROOT / "validation.extension.json")
    out = {"replica": ev.train.digest(folder / "val_scores.csv")}
    for mode in ["full", "dan"]:
        ds = ev.p4.evaluation("val", dan=mode == "dan")
        family = ev.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
        folds = list(ev.link.cv.make_folds(ds, family, "family"))
        entries = out[mode] = {}
        for arm in ["base", "S24", "base84"]:
            raw = np.stack(
                [
                    ev.read_scores(
                        (
                            folder
                            if i == 2 and arm == "base84"
                            else s.folder(
                                "base" if arm == "base84" else arm, i, "extension"
                            )
                        )
                        / "val_scores.csv",
                        ds,
                        frames,
                    )
                    for i in range(3)
                ]
            )
            pred = np.sign(raw[:, 0, ds.ib] - raw[:, 0, ds.ia])
            res = entries[arm] = {}
            for ids in [(0, 1, 2), (0, 1), (0, 2), (1, 2)]:
                loss, _ = ev.crossfit(ds, folds, *raw[list(ids)].mean(axis=0))
                dis = [
                    np.average(pred[a] != pred[b], weights=ds.weight)
                    for a, b in itertools.combinations(ids, 2)
                ]
                m = res["".join(map(str, ids))] = [
                    float(np.average(loss[k], weights=ds.weight))
                    for k in ("floor", "acc")
                ] + [float(np.mean(dis))]
                if len(ids) == 3:
                    if arm == "base84":
                        ref = ev.job.read(rep / "validation.ensemble.json")[mode][
                            "groups"
                        ]["all"]["metrics"]
                        np.testing.assert_allclose(
                            m[:2],
                            [ref["D.bt.floor"], ref["D.bt.acc"]],
                            rtol=0,
                            atol=1e-9,
                        )
                    else:
                        ref = r[mode]["groups"]["all"]["metrics"]
                        np.testing.assert_allclose(
                            m,
                            [
                                ref[arm + "." + k]
                                for k in (
                                    "ensemble.nll",
                                    "ensemble.acc",
                                    "disagreement",
                                )
                            ],
                            rtol=0,
                            atol=1e-9,
                        )
        for a in ["base", "base84"]:
            for k in entries[a]:
                print(
                    mode,
                    a,
                    k,
                    np.round(entries[a][k], 7),
                    np.round(np.subtract(entries["S24"][k], entries[a][k]), 7),
                )
    out["columns"] = ["nll", "acc", "disagreement"]
    ev.train.dump(s.ROOT / "sensitivity.json", out)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
