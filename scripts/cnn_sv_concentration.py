"""Concentration of validation NLL changes at fixed weights and calibration."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/cnn_p4"
OUT = RUN / "sv_const_audit"


def main():
    rows = pd.read_parquet(
        ROOT / "data/processed/cnn_p4_fixed180_a995_s1.parquet",
        filters=[("split", "==", "val")],
        columns=["player_id", "beatmap_id", "loss"],
    )
    rows["n"] = rows.groupby("player_id").beatmap_id.transform("size")
    passed = rows.loss <= np.log1p(-0.965)
    pairs = rows[~passed].merge(rows[passed], on=["player_id", "n"])
    assert len(pairs) == 43524
    x, y = pairs.beatmap_id_x.to_numpy(), pairs.beatmap_id_y.to_numpy()
    w = 2 / (pairs.n.to_numpy() - 1)
    w /= w.sum()
    scores = pd.read_csv(RUN / "sv_filter/replay.csv", index_col=0)
    f = pd.read_csv(RUN / "sv_filter/features.csv", index_col=0).query('split=="val"')
    changes = {}
    for label in ["cnn01", "cnn04", "H60"]:
        loss = []
        for seed in range(3):
            if label == "H60":
                a, b = scores[f"H60_{seed}"], scores[f"flat_H60_{seed}"]
            elif label == "cnn04":
                a, b = scores[f"no_kiai_{seed}"], scores[f"no_scroll_kiai_{seed}"]
            else:
                a, b = [
                    pd.read_csv(
                        RUN / f"input_ablation/{seed}/{arm}/val_scores.csv", index_col=0
                    ).score
                    for arm in ["no_kiai", "no_scroll_kiai"]
                ]

            def margin(s):
                return s.loc[x].to_numpy() - s.loc[y].to_numpy()

            def fit(m):
                return minimize_scalar(
                    lambda beta: w @ np.logaddexp(0, -beta * m),
                    bounds=(0, 10),
                    method="bounded",
                ).x

            z, zz = margin(a), margin(b)
            beta = fit(z)
            loss.append(
                np.logaddexp(0, -zz * (beta if label == "H60" else fit(zz)))
                - np.logaddexp(0, -z * beta)
            )
        changes[label] = w * np.mean(loss, axis=0)
    np.testing.assert_allclose(
        [v.sum() for v in changes.values()], [0.045993, 0.058246, 0.095797], atol=1e-6
    )
    groups = {"pulse1": f.index[f.sv_rate >= 1]}
    for name in ["big_active_rate", "exposure_4", "sv_rate"]:
        for k in [3, 5, 10, 20, 30, 40, 50]:
            groups[f"{name}_{k}"] = f[name].nlargest(k).index
    for name, delta in changes.items():
        impact = (
            pd.Series(np.r_[delta, delta], index=np.r_[x, y]).groupby(level=0).sum()
        )
        for k in [3, 5, 10, 20]:
            groups[f"{name}_{k}"] = impact.nlargest(k).index
    table = []
    for key, ids in groups.items():
        mask = np.isin(x, ids) | np.isin(y, ids)
        item = dict(group=key, n=len(ids), pairs=mask.sum(), weight=w[mask].sum())
        for name, delta in changes.items():
            item[name + "_share"] = delta[mask].sum() / delta.sum()
            item[name + "_rest"] = delta[~mask].sum() / w[~mask].sum()
        item["ids"] = " ".join(map(str, ids))
        table.append(item)
    out = pd.DataFrame(table).set_index("group")
    OUT.mkdir(exist_ok=True, parents=True)
    out.to_csv(OUT / "concentration.csv")
    print(out.drop(columns="ids").round(5).to_string())
    for key in ["cnn01_5", "H60_5", "big_active_rate_10"]:
        print(key, groups[key].tolist())


if __name__ == "__main__":
    main()
