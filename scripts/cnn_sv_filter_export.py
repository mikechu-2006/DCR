"""Publish a derived development split without changing source P4, its manifest, or test."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv_filter as analysis  # noqa: E402

OUT = analysis.OUT
data = analysis.replay.rf.data
dump = analysis.replay.rf.train.dump
save = analysis.replay.rf.train.save_file


def coverage(raw):
    counts = raw.groupby("player_id", sort=False).size()
    active = raw[raw.player_id.isin(counts.index[counts >= 2])]
    return dict(
        records=len(raw),
        charts=int(raw.beatmap_id.nunique()),
        accounts=int(raw.player_id_base.nunique()),
        segments=int((counts >= 2).sum()),
        eligible=len(active),
        eligible_accounts=int(active.player_id_base.nunique()),
        pairs=int((counts * (counts - 1) // 2).sum()),
    )


def conditional(ds, mask, scores, summary, families):
    # All diagnostic masks share their parent population's calibration.
    result = {}
    wt = ds.weight * mask
    for method in ("ablation04", "h60"):
        pos, neg = scores[method]
        b = summary[method]["beta"]
        diff = np.array(
            [ds.losses(neg[i], b[3 + i]) - ds.losses(pos[i], b[i]) for i in range(3)]
        )
        change = diff.mean(0)
        result[method] = dict(
            delta=float(np.average(change, weights=wt)),
            seeds=np.average(diff, weights=wt, axis=1).tolist(),
            ci=analysis.bootstrap(ds, wt, {"gap": change})["gap"],
            leave_family=analysis._loo(ds.ia, ds.ib, wt, families, change),
        )
    return dict(
        pairs=int(mask.sum()),
        accounts=int(len(np.unique(ds.account[mask]))),
        involved_charts=int(np.unique(np.r_[ds.ia[mask], ds.ib[mask]]).size),
        weight=float(wt.sum() / ds.weight.sum()),
        **result,
    )


def export(rule):
    os.umask(0o077)
    report = json.loads((OUT / "evaluation.json").read_text())
    if (
        report["features"] != analysis.digest(OUT / "features.csv")
        or report["replay"] != analysis.digest(OUT / "replay.csv")
        or report["source"] != analysis.digest(analysis.__file__)
    ):
        raise ValueError("Stale rule evaluation")
    stats = report["results"][rule]
    f = pd.read_csv(OUT / "features.csv", float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True
    )
    drop = analysis.candidates(f)[rule]
    original = pd.read_parquet(data.SPLIT, filters=[("split", "in", ["train", "val"])])
    actual = (
        original[["beatmap_id", "split"]]
        .drop_duplicates()
        .set_index("beatmap_id", verify_integrity=True)
    )
    assert actual.loc[f.index, "split"].equals(f.split) and len(actual) == len(f)
    excluded = f.index[drop]
    keep = (
        original.loc[~original.beatmap_id.isin(excluded)].copy().reset_index(drop=True)
    )
    assert set(keep.beatmap_id) == set(f.index[~drop])
    summary = dict(
        rule=rule,
        source_sha256=analysis.digest(data.SPLIT),
        features_sha256=report["features"],
        evaluation_sha256=analysis.digest(OUT / "evaluation.json"),
        input="P4 train and val only",
        test_included=False,
        coverage={},
    )
    for split in ("train", "val"):
        before, after = (
            coverage(rows[rows.split == split]) for rows in (original, keep)
        )
        for key in ("records", "charts", "segments", "eligible", "pairs"):
            assert after[key] == stats[split][key]
        summary["coverage"][split] = dict(
            before=before,
            after=after,
            removed={k: before[k] - v for k, v in after.items()},
        )
    for key in ("player_id", "player_id_base", "beatmap_id"):
        assert not set(keep.loc[keep.split == "train", key]) & set(
            keep.loc[keep.split == "val", key]
        )
    val = analysis.validation_set(original)
    sub = analysis.EvalSet(keep, "val")
    old, new = (analysis.target_set(v) for v in (val, sub))
    assert len(new.y) == stats["val"]["dan_pairs"]
    vf = f.loc[val.ids]
    fam = (
        pd.read_csv(data.RUN_DIR / "val_features.csv")
        .set_index("beatmap_id")
        .beatmapset_id
    )
    score, _ = analysis.scores(val, vf)
    selected = vf.index.isin(sub.ids)
    rem = (~selected)[old.ia] | (~selected)[old.ib]
    summary["removed_original_dan"] = conditional(
        old, rem, score, report["results"]["none"]["dan"], fam.loc[val.ids].to_numpy()
    )
    idx = vf.index.get_indexer(sub.ids)
    subscores = {k: (x[:, idx], z[:, idx]) for k, (x, z) in score.items()}
    exposed = f.loc[sub.ids].exposure_1s.to_numpy()
    high = np.maximum(exposed[new.ia], exposed[new.ib])
    summary["retained_exposure_bands"] = {}
    for a, b in ((0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 1.01)):
        mask = (high >= a) & (high < b)
        if mask.any():
            summary["retained_exposure_bands"][str(a)] = conditional(
                new, mask, subscores, stats["dan"], fam.loc[sub.ids].to_numpy()
            )
    path = OUT / rule
    path.mkdir(exist_ok=True)
    save(path / "development.parquet", lambda p: keep.to_parquet(p, index=False))
    pd.testing.assert_frame_equal(pd.read_parquet(path / "development.parquet"), keep)
    save(path / "excluded.csv", lambda p: f.loc[excluded].to_csv(p))
    save(path / "retained.csv", lambda p: f.loc[~drop, ["split"]].to_csv(p))
    summary["sha256"] = {
        name: analysis.digest(path / name)
        for name in ("development.parquet", "retained.csv", "excluded.csv")
    }
    dump(path / "manifest.json", summary)
    print(path, summary["coverage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rule")
    export(parser.parse_args().rule)
