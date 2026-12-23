"""Fixed predictions, fixed beta and fixed weights for duration sensitivity checks."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_length as main  # noqa: E402


def check():
    output = main.ROOT / "analysis"
    report = json.loads((output / "summary.json").read_text())["full"]
    val = main.p4.evaluation("val")
    test = main.p4.evaluation("test")
    frames = main.p4.ChartCache().frames
    meta = main.p4.chart_table().loc[test.ids]
    data, ref, _ = main.load_scores(main.ROOT, main.ARMS, main.SEEDS, val, test, frames)
    losses = {
        key: test.losses(test.vector(scores), report["scales"][key])
        for key, scores in data["test"].items()
    }
    for arm in main.ARMS:
        losses[arm] = np.mean([losses[f"{arm}_{s}"] for s in main.SEEDS], axis=0)
    losses["DCR_old_beta"] = test.losses(test.vector(data["test"]["DCR"]),
                                         ref["full"]["original_scales"]["DCR"])
    masks = main.duration_masks(test, [frames[i] for i in test.ids])
    z = meta.exposed.eq(0).to_numpy()
    fam = meta.beatmapset_id.eq(2342737).to_numpy()
    selections = {
        "SV35": masks["all"],
        "zero_exposure_both": z[test.ia] & z[test.ib],
        "any_exposure": ~z[test.ia] | ~z[test.ib],
        "without_2342737": ~(fam[test.ia] | fam[test.ib]),
        "with_2342737": fam[test.ia] | fam[test.ib],
    }
    rows = []
    for name, selected in selections.items():
        for k in ("all", *main.CELLS, "any_short", "both_long"):
            use = masks[k] & selected
            if not use.any():
                continue
            w = test.weight[use]
            scores = {m: np.average(losses[m][use], weights=w)
                      for m in (*main.ARMS, *main.REFERENCES, "DCR_old_beta")}
            if name == "SV35":
                for m in (*main.ARMS, *main.REFERENCES):
                    np.testing.assert_allclose(scores[m], report["groups"][k]["nll"][m], atol=1e-12, rtol=0)
            rows.append(dict(sample=name, group=k, pairs=int(use.sum()),
                             fraction=w.sum()/test.weight[masks[k]].sum(), **scores))
    table = pd.DataFrame(rows)
    table.to_csv(output / "sensitivity.csv", index=False)
    print(table[table.group.isin(["all", "LL", "both_long"])].round(6).to_string(index=False))


if __name__ == "__main__":
    check()
