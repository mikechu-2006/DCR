"""Post hoc Old90 diagnostics. Run after cnn_sv35_old90_eval.py."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_eval as e  # noqa: E402
from scripts.master_table_fixed180 import pairs, weights  # noqa: E402


def training():
    t = e
    r = t.p4.load_records("train")
    ids = sorted(r.beatmap_id.unique())
    pos = {k: i for i, k in enumerate(ids)}
    raw = {}
    for a in ("Old50", "L", "Old90", "F", "P"):
        for s in range(3):
            f = t.folder(a, s)
            d, u = t.audit.predictions(f, ids, "train")
            raw[a + str(s)] = (d, u, t.read(f / "result.json")["link"])
    tot = {k: np.zeros(2) for k in raw}
    num = mass = 0
    for _, sub in r.groupby(pd.factorize(r.player_id)[0] // 1200):
        if not sub.player_id.duplicated().any():
            continue
        p = pairs(sub, pos)
        w = weights("record", p["pn"], p["n_players"])
        num += len(w)
        mass += w.sum()
        for k, (d, u, link) in raw.items():
            v = t.audit.metrics("V", d, u, link, p["ia"], p["ib"], p["y"], w)
            tot[k] += np.array([v["nll"], v["acc"]]) * w.sum()
    assert num == 4920549
    out = {
        k: dict(nll=x[0] / mass, acc=x[1] / mass, u_sd=raw[k][1].std())
        for k, x in tot.items()
    }
    for a in ("Old50", "L", "Old90", "F", "P"):
        print(
            a,
            np.mean([list(out[a + str(s)].values()) for s in range(3)], axis=0),
            flush=True,
        )
    t.ev.write(
        t.OUT / "native_train.json", dict(pairs=num, weight=float(mass), models=out)
    )


def diagnostics():
    val = e.read(e.OUT / "val_fit.json")
    test = e.read(e.OUT / "heldout.json")
    assert e.sha(e.OUT / "val_fit.json") == test["val_fit_sha256"]
    for split in ["val", "test"]:
        for a in ["Old50", "L", "Old90", "F", "P"]:
            tables = [
                pd.read_csv(e.folder(a, s) / (split + "_scores.csv"))
                .set_index("beatmap_id")
                .sort_index()
                for s in range(3)
            ]
            us = pd.concat([z.u for z in tables], axis=1)
            assert us.notna().all().all()
            print(
                split,
                a,
                "u SD",
                us.std().round(3).tolist(),
                "u corr",
                us.corr().values[np.triu_indices(3, 1)].round(3),
                "length",
                round(us.mean(axis=1).corr(np.log(tables[0].n_frames)), 3),
            )

    hard_groups = {}
    frames = e.p4.ChartCache().frames
    families = e.p4.chart_table().beatmapset_id
    result = {}
    for name, dan in e.budget.MODES.items():
        ds = e.p4.evaluation("test", dan=dan)
        scores, _ = e.load(ds, frames)
        params = val["modes"][name]["members"]["ensemble"]["parameters"]
        entries = {
            a: e.budget.losses(
                e.ev.oriented(ds, scores[a]["ensemble"]), ds.y, params[a]
            )["sat"]
            for a in ("O", "L", "Ld", "Old90", "Old90d", "Fd", "F")
        }
        contrasts = [
            ("Ld", "O"),
            ("Ld", "Old90d"),
            ("Fd", "Old90d"),
            ("L", "Old90"),
            ("F", "Old90"),
            ("L", "O"),
        ]
        row = e.ev.paired(
            ds,
            families.loc[ds.ids].to_numpy(),
            np.ones(len(ds.y), bool),
            entries,
            contrasts,
            2000,
        )
        for a, nll in row["metrics"].items():
            np.testing.assert_allclose(
                nll,
                test["modes"][name]["metrics"]["ensemble"]["all"]["metrics"][
                    a + ".sat"
                ],
                rtol=0,
                atol=1e-12,
            )
        for label, z in row["contrasts"].items():
            print(name, label, *(f"{q:+.6f}" for q in [z["delta"], *z["account95"]]))
        result[name] = row

        d = scores["O"]["ensemble"][0]
        u = scores["L"]["ensemble"][1]
        hard = d >= np.quantile(d, 0.8)
        kind = hard[ds.ia].astype(int) + hard[ds.ib].astype(int)
        print(name, hard.sum(), len(d), u[hard].std(), u[~hard].std())
        rows = []
        for i in range(3):
            mask = kind == i
            w = ds.weight[mask]
            frac = w.sum() / ds.weight.sum()
            row = dict(pairs=int(mask.sum()), share=frac)
            row.update({k: np.average(x[mask], weights=w) for k, x in entries.items()})
            row["u_contribution"] = frac * (row["L"] - row["Ld"])
            row["total_contribution"] = frac * (row["L"] - row["O"])
            print(i, row)
            rows.append(row)
        for a in entries:
            np.testing.assert_allclose(
                sum(row[a] * row["share"] for row in rows),
                test["modes"][name]["metrics"]["ensemble"]["all"]["metrics"][
                    a + ".sat"
                ],
                rtol=0,
                atol=1e-12,
            )
        hard_groups[name] = rows

    e.ev.write(e.OUT / "d_only_pairs.json", result)
    e.ev.write(e.OUT / "hard.json", hard_groups)


if __name__ == "__main__":
    training()
    diagnostics()
