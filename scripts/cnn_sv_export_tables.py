"""Publish chart-level evidence and reversible research masks only, never raw player scores."""

from __future__ import annotations
import json
from pathlib import Path
import sys

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import cnn_sv_evidence as ev  # noqa: E402

OUT = ev.OUT
TABLES = ROOT / "docs/plans/sv_extreme"
FEATURES = ["big_active_rate", "motion_dense", "exposure_4"]
FLAGS = [
    "content_only",
    "motion_only",
    "hybrid_motion50_twin",
    "hybrid_motion40_twin",
    "hybrid_repeat50_twin",
    "active_4_twin",
    "motion_or_repeat",
    "motion_or_supported",
    "motion_or_repeat_or_supported",
    "motion_or_frequency",
]


def label(bid):
    path = ROOT / "data/osu_cache" / f"{bid}.osu"
    text = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    return [
        next((s[len(key) :].strip() for s in text if s.startswith(key)), "")
        for key in ("Title:", "Version:")
    ]


def report():
    TABLES.mkdir(parents=True, exist_ok=True)
    f = ev.study.features()
    masks = ev.evidence(f)
    docs = json.loads((OUT / "paired_sensitivity.json").read_text())
    pairs = pd.DataFrame(docs["all"]["by_twin"]).set_index("sv")
    aux = pd.DataFrame(docs["outside_val"]["by_twin"]).set_index("sv")
    pairs = pairs[
        [
            "flat",
            "n",
            "sv_lower",
            "sv_higher",
            "ties",
            "sv_mean",
            "flat_mean",
            "gap_median",
            "only_flat",
            "only_sv",
            "sign_p_holm",
            "crossing_p_holm",
        ]
    ]
    pairs = pairs.join(aux[["n", "crossing_p_holm"]].add_prefix("outside_val_"))
    pairs = pairs.join(f[["split", *FEATURES]])
    pairs[["title", "version"]] = [label(i) for i in pairs.index]
    tab = f[["split", *FEATURES]].copy()
    for key in FLAGS:
        tab[key] = masks[key].astype(int)
    tab["paired_crossing"] = masks["paired"].astype(int)
    tab["choice_holm"] = masks["choice"].astype(int)
    tab["structural_twin"] = masks["structural"].astype(int)
    tab["cs_support_present"] = (f.cs_support > 0).astype(int)
    # Keep only cards an analyst could reasonably need to review. All IDs
    # absent from this list are retained under every reported candidate.
    tab = tab.loc[tab[FLAGS].max(axis=1) > 0].copy()
    tab[["title", "version"]] = [label(i) for i in tab.index]
    for key in FLAGS:
        assert set(tab.index[tab[key] == 1]) == set(f.index[masks[key]])
    for col in ("title", "version"):
        # Keep metadata safe to open in spreadsheet applications.
        for frame in (tab, pairs):
            frame[col] = frame[col].map(
                lambda x: "'" + x if x.startswith(("=", "+", "-", "@")) else x
            )
    pairs.sort_values("big_active_rate", ascending=False).to_csv(
        TABLES / "paired_charts.csv", float_format="%.9g"
    )
    tab.sort_values("big_active_rate", ascending=False).to_csv(
        TABLES / "candidate_charts.csv", float_format="%.12g"
    )
    for name in FLAGS:
        values = masks[name]
        count = {
            k: int(np.sum(values & (f.split == k).to_numpy())) for k in ["train", "val"]
        }
        print(name, count)
    print("Union", len(tab), "matched twins", len(pairs))


def comparison_table():
    """Publish exact denominators, calibrated losses, and paired uncertainty."""
    rows = []
    for model in ("early", "warm", "M"):
        for extra in (False, True):
            name = model + ("_evidence" if extra else "")
            source = OUT / (name + ".json" if extra else model + "_details.json")
            data = json.loads(source.read_text())["rules"]
            contrast = json.loads((OUT / f"{name}_contrast.json").read_text())
            assert contrast["source"] == ev.study.digest(source)
            for rule, record in data.items():
                if extra and rule in ("active_4", "none"):
                    continue
                training, validation = record["train"], record["val"]
                for mode in ("dan", "full"):
                    a = record[mode]
                    paired = contrast["rules"][rule][mode]
                    rows.append(
                        dict(
                            model=model,
                            metric=mode,
                            rule=rule,
                            removed=13106 - training["charts"] - validation["charts"],
                            train_charts=training["charts"],
                            train_records=training["records"],
                            train_pairs=training["pairs"],
                            val_charts=validation["charts"],
                            val_records=validation["records"],
                            comparisons=validation[
                                "dan_pairs" if mode == "dan" else "pairs"
                            ],
                            nll_with=a["nll_with"],
                            nll_without=a["nll_without"],
                            gap=a["gap"],
                            seed0=a["by_seed"][0],
                            seed1=a["by_seed"][1],
                            seed2=a["by_seed"][2],
                            acc_delta=a["accuracy_delta"],
                            account_low=a["ci95"][0],
                            account_high=a["ci95"][1],
                            loo_low=a["loo"]["min"],
                            loo_high=a["loo"]["max"],
                            relative_F4=paired["diff"],
                            relative_low=paired["ci95"][0],
                            relative_high=paired["ci95"][1],
                            relative_loo_low=paired["loo_min"],
                            relative_loo_high=paired["loo_max"],
                        )
                    )
    table = pd.DataFrame(rows)
    assert not table.duplicated(["model", "metric", "rule"]).any()
    np.testing.assert_allclose(
        table.gap, table.nll_without - table.nll_with, atol=1e-10
    )
    np.testing.assert_allclose(
        table.gap, table[["seed0", "seed1", "seed2"]].mean(axis=1), atol=1e-10
    )
    table.to_csv(TABLES / "native_comparisons.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    report()
    comparison_table()
