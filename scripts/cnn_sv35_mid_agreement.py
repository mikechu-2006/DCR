"""Cross-account label agreement within the same chart pair on historical A995 train."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_midtrain_plan as plan


def others(key, user, weights, direction):
    def total(code):
        i = pd.factorize(code, sort=False)[0]
        return np.bincount(i, weights)[i], np.bincount(i, weights * direction)[i]

    w, v = total(key)
    own_w, own_v = total(key * (user.max() + 1) + user)
    return w - own_w, v - own_v


def main():
    p4 = plan.old.p4
    rows = (
        p4.load_records("train")
        .sort_values(["player_id", "beatmap_id"])
        .reset_index(drop=True)
    )
    i, j = np.concatenate(
        [
            g[np.array(np.triu_indices(len(g), 1))]
            for g in rows.groupby("player_id", sort=False).indices.values()
            if len(g) > 1
        ],
        axis=1,
    )
    w = 2.0 / (rows.groupby("player_id").beatmap_id.transform("size").to_numpy()[i] - 1)
    assert len(w) == 4920549 and np.isclose(
        w.sum(), p4.manifest()["coverage"]["train"]["comparable_records"]
    )
    chart, ids = pd.factorize(rows.beatmap_id, sort=True)
    user = pd.factorize(rows.player_id_base)[0]
    loss = rows.loss.to_numpy(float)
    assert np.all(chart[i] < chart[j]) and np.array_equal(user[i], user[j])
    pair = chart[i] * len(ids) + chart[j]
    u = user[i]
    y = np.sign(loss[j] - loss[i])
    a = np.sqrt(plan.budget(loss[i], loss[j]))
    group = np.digitize(a, np.array([0.3, 0.5], np.float32))
    tied = float(w[y == 0].sum() / w.sum())
    keep = y != 0
    pair, u, w, y, group = (v[keep] for v in (pair, u, w, y, group))
    wa, va = others(pair, u, w, y)
    ws, vs = others(3 * pair + group, u, w, y)
    assert np.min(wa - ws) > -1e-8
    common = (ws > 1e-8) & (wa - ws > 1e-8)
    out = dict(tied_weight=tied)
    for name, mask in (
        ("all", common),
        ("low", common & (group == 0)),
        ("middle", common & (group == 1)),
        ("high", common & (group == 2)),
    ):
        row = out[name] = dict(
            pairs=int(mask.sum()),
            weight=w[mask].sum() / w.sum(),
            charts_pairs=int(np.unique(pair[mask]).size),
        )
        for arm, mass, vote in (
            ("any", wa, va),
            ("same", ws, vs),
            ("different", wa - ws, va - vs),
        ):
            margin = y[mask] * vote[mask] / mass[mask]
            row[arm] = dict(
                agreement=np.average((1 + margin) / 2, weights=w[mask]),
                majority=np.average(
                    (1 + np.sign(np.round(margin, 12))) / 2, weights=w[mask]
                ),
            )
    print(json.dumps(out, indent=2))
    dest = plan.ROOT / "diagnostic"
    dest.mkdir(exist_ok=True)
    (dest / "agreement.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
