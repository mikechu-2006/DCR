"""Exploratory evidence overlays for native SV experiments, development only.

Existing discovery/confirmation masks are unchanged. No loss or per-user
score is an input to these masks. Twin evidence uses non-validation users.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import cnn_sv_extreme as study  # noqa: E402

OUT = study.OUT


def evidence(f):
    studies = json.loads((OUT / "paired_sensitivity.json").read_text())
    twin = pd.DataFrame(studies["outside_val"]["by_twin"]).set_index("sv")
    assert len(twin) == 20 and twin.index.isin(f.index).all()
    paired = f.index.isin(twin.index[twin.crossing_p_holm < 0.05])
    structural = f.index.isin(twin.index)
    choice = pd.read_csv(OUT / "choice.csv", index_col="beatmap_id").loc[f.index]
    assert np.array_equal(choice.split, f.split)
    selected = choice.holm_all.to_numpy() < 0.05
    prior = study.candidates(f)
    masks = {
        "none": prior["none"],
        "active_4": prior["active_4"],
        "paired": paired,
        "choice": selected,
        "paired_or_choice": paired | selected,
        "structural": structural,
    }
    for key in (
        "active_motion40",
        "active_motion50",
        "hybrid_motion40",
        "hybrid_motion50",
        "hybrid_repeat50",
        "active_4",
    ):
        masks[key + "_twin"] = prior[key] | paired
    masks["content_only"] = prior["active_motion40"] | structural
    masks["motion_only"] = prior["motion_0.4"] | structural
    masks["repeat_only"] = prior["active_repeat50"] | structural
    # Exploratory union after seeing M seeds 0 and 1. Retain the original
    # component thresholds; these rows are not independent validation.
    masks["motion_or_repeat"] = masks["motion_only"] | masks["repeat_only"]
    masks["motion_or_supported"] = masks["motion_only"] | prior["active_cs"]
    masks["motion_or_repeat_or_supported"] = (
        masks["motion_only"] | prior["hybrid_repeat50"]
    )
    masks["motion_or_frequency"] = masks["motion_only"] | prior["active_4"]
    # The pre-existing frequency threshold guards against players using CS
    # for unrelated reasons. The Holm choice test is tighter than one user.
    masks["motion50_choice_twin"] = (
        prior["active_motion50"] | paired | (selected & prior["active_4"])
    )
    return masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "label", help="early, warm, M, or stage followed by _01 for interim results"
    )
    args = parser.parse_args()
    obj = json.loads((OUT / f"{args.label}_details.json").read_text())
    assert obj["source"] == study.digest(study.__file__)
    f = study.features()
    tr = (f.split == "train").to_numpy()
    vf = f[~tr]
    masks = evidence(f)
    rows = study.base.development_rows(with_train=True)
    val = study.base.validation_set(rows)
    assert list(vf.index) == val.ids
    ti = study.base.segment_info(rows[rows.split == "train"], f[tr].index)
    vi, segments, dan, _ = study.base.comparisons(val, vf, {})
    family = (
        pd.read_csv(study.RUN / "val_features.csv", index_col="beatmap_id")
        .loc[val.ids]
        .beatmapset_id.to_numpy()
    )
    scores = study.native_scores(obj["model"], obj["seeds"], vf)
    d = study.changes(dan, scores)
    full = study.changes(val, scores)
    cache = {}
    counts = []
    details = {}
    for key, drop in masks.items():
        train_count, tc = study.base.remaining(ti, ~drop[tr])
        count, vc = study.base.remaining(vi, ~drop[~tr])
        for n, stats in [(train_count, tc), (count, vc)]:
            stats["singleton_records"] = int((n == 1).sum())
        mask = drop[~tr].tobytes()
        if mask not in cache:
            w = study.base.reweight(val, (~drop[~tr], count), segments)
            wd = w[dan.mask]
            info, delta = study.evaluate(dan, d, wd, True, family)
            fa, _ = study.evaluate(val, full, w, True, family)
            cache[mask] = dict(dan=info, full=fa), wd, delta
        result, wd, delta = cache[mask]
        if key == "none":
            original = delta
        vc["dan_pairs"] = int((wd > 0).sum())
        info = result["dan"]
        details[key] = dict(train=tc, val=vc, **result)
        counts.append(
            dict(
                rule=key,
                charts=int(drop.sum()),
                train_drop=int(drop[tr].sum()),
                val_drop=int(drop[~tr].sum()),
                train_records=tc["records"],
                train_pairs=tc["pairs"],
                dan_pairs=vc["dan_pairs"],
                delta=info["gap"],
                full_delta=result["full"]["gap"],
                gain_share=float(
                    (original @ (dan.weight * (wd == 0))) / (original @ dan.weight)
                ),
                cs_pairs=int(f.match7[drop].sum()),
                cs_only=int(f.over965[drop].sum()),
            )
        )
    for name in ("none", "active_4"):
        np.testing.assert_allclose(
            details[name]["dan"]["gap"], obj["rules"][name]["dan"]["gap"]
        )
    for name in (
        "active_motion40",
        "hybrid_motion40",
        "hybrid_motion50",
        "hybrid_repeat50",
        "active_4",
    ):
        if np.array_equal(masks[name + "_twin"][~tr], study.candidates(f)[name][~tr]):
            np.testing.assert_allclose(
                details[name + "_twin"]["dan"]["gap"], obj["rules"][name]["dan"]["gap"]
            )
    table = pd.DataFrame(counts)
    table.to_csv(OUT / f"{args.label}_evidence.csv", index=False)
    study.dump(
        OUT / f"{args.label}_evidence.json",
        dict(source=study.digest(__file__), rules=details),
    )
    print(
        table[["rule", "charts", "train_pairs", "dan_pairs", "delta", "gain_share"]]
        .round(6)
        .to_string(index=False)
    )
    # Save only chart membership. This file is invariant to model labels and scores.
    signals = f[
        ["split", "big_active_rate", "exposure_4", "motion_dense", "cs_support"]
    ].copy()
    signals["duo_p"] = signals.index.map(
        pd.DataFrame(
            json.loads((OUT / "paired_sensitivity.json").read_text())["outside_val"][
                "by_twin"
            ]
        )
        .set_index("sv")
        .crossing_p_holm
    )
    for key, drop in masks.items():
        if key != "none":
            signals[key] = drop
    signals.to_csv(OUT / "candidate_flags.csv")
    assert not (signals.content_only & ~signals.structural & ~signals.active_4).any()
    print(
        "Additional charts relative to strict native M candidates:",
        int(
            (
                signals.content_only
                & signals.structural
                & ~study.candidates(f)["active_motion40"]
            ).sum()
        ),
    )


if __name__ == "__main__":
    main()
