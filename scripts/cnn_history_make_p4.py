"""Build the CNN development split without changing the fixed180 outer test block."""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.step1_p4_split import _stratified  # noqa: E402

SOURCE = ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet"
METADATA = SOURCE.with_name("beatmap_meta_full.csv")
CHARTS = ROOT / "manifests/report_charts.csv.gz"
OUTPUT = SOURCE.with_name("cnn_p4_fixed180_a995_s1.parquet")
REPORT = ROOT / "manifests/cnn_p4_fixed180_a995_s1.json"
HASHES = {SOURCE: "8b5f7816b930b4ca976c8552f62ae463544a84a9de4c2543a17517d50d18a710",
          METADATA: "08cb478425462427afe4fabbebd7776f4f98d610038f341756e5e5e66f855451",
          CHARTS: "23ea2350b6e11635dc5ce1de96b609ea340d069060b683b1ca2bd66382439abd"}
SPLITS = ("train", "val", "test")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assign(dev):
    """dev has only identifiers. Keep the protocol used by cnn_history_p4_audit."""
    activity = dev.groupby("player_id_base", sort=True).size()
    popularity = dev.groupby("beatmapset_id", sort=True).player_id_base.nunique()
    train_players = activity.index[_stratified(activity.index.to_numpy(), activity.to_numpy(), .75, 3, 5)]
    train_sets = popularity.index[_stratified(popularity.index.to_numpy(), popularity.to_numpy(), .80, 4, 5)]
    player = dev.player_id_base.isin(train_players)
    family = dev.beatmapset_id.isin(train_sets)
    return pd.Series(np.select([player & family, ~player & ~family, player & ~family],
                               ["train", "val", "train_account_val_set"], default="val_account_train_set"),
                     index=dev.index)


def check(rows, source, families):
    """All fields, row order, and dtypes must survive the split, including test."""
    if set(rows.split.unique()) != set(SPLITS) or rows.isna().any(axis=None):
        raise ValueError("Unexpected splits or missing values")
    if rows.duplicated(["player_id", "beatmap_id"]).any() or not np.isfinite(rows.loss).all():
        raise ValueError("Ambiguous segment-chart record or nonfinite loss")
    pd.testing.assert_frame_equal(source[source.split == "test"].reset_index(drop=True),
                                  rows[rows.split == "test"].reset_index(drop=True), check_exact=True)
    parts = {key: group.assign(beatmapset_id=group.beatmap_id.map(families))
             for key, group in rows.groupby("split")}
    overlap = {}
    for a, b in combinations(SPLITS, 2):
        overlap[f"{a}_{b}"] = {col: len(set(parts[a][col]) & set(parts[b][col]))
                                for col in ("player_id_base", "player_id", "beatmap_id", "beatmapset_id")}
        if any(overlap[f"{a}_{b}"].values()):
            raise ValueError(f"Split overlap: {overlap}")
    counts = {}
    for key, table in parts.items():
        n = table.groupby("player_id").size()
        use = table[table.player_id.isin(n[n >= 2].index)]
        counts[key] = dict(records=len(table), accounts=table.player_id_base.nunique(),
                           charts=table.beatmap_id.nunique(), families=table.beatmapset_id.nunique(),
                           segments=len(n), comparable_accounts=use.player_id_base.nunique(),
                           comparable_charts=use.beatmap_id.nunique(), comparable_segments=int((n >= 2).sum()),
                           comparable_records=len(use), pairs=int((n*(n-1)//2).sum()))
    return dict(coverage=counts, overlap=overlap, exact_test_rows=True)


def build():
    for path, expected in HASHES.items():
        if sha(path) != expected:
            raise ValueError(f"Source revision mismatch: {path}")
    charts = pd.read_csv(CHARTS).set_index("beatmap_id", verify_integrity=True)
    meta = pd.read_csv(METADATA, usecols=["beatmap_id", "beatmapset_id", "checksum"])
    meta = meta.set_index("beatmap_id", verify_integrity=True).loc[charts.index]
    if not charts.checksum.equals(meta.checksum) or not (meta.beatmapset_id > 0).all():
        raise ValueError("Mapset metadata do not match chart revision")
    source = pd.read_parquet(SOURCE)
    rows = source[source.beatmap_id.isin(charts.index)].copy().reset_index(drop=True)
    if len(rows) != 548827 or len(source[source.split == "test"]) != 102782:
        raise ValueError("Unexpected development or test coverage")
    dev = rows.loc[rows.split.isin(["train", "val"]), ["player_id_base", "beatmap_id"]].copy()
    dev["beatmapset_id"] = dev.beatmap_id.map(meta.beatmapset_id)
    block = assign(dev)
    keep = block.isin(["train", "val"])
    rows.loc[block.index[keep], "split"] = block[keep]
    rows = rows.drop(index=block.index[~keep]).reset_index(drop=True)
    report = check(rows, source, meta.beatmapset_id)
    report.update(protocol="cnn_p4_fixed180_a995_s1", split_seed=1, player_seed=3, family_seed=4,
                  strata=5, train_account_fraction=.75, train_family_fraction=.80,
                  dev_records=len(dev), excluded_outside_manifest=len(source)-548827,
                  excluded_cross_blocks=block[~keep].value_counts().to_dict(),
                  sources={str(p.relative_to(ROOT)): h for p, h in HASHES.items()})
    return rows, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing files without writing")
    args = parser.parse_args()
    rows, report = build()
    # Hash the logical content for portability between parquet library versions.
    report["rows_sha256"] = hashlib.sha256(
        pd.util.hash_pandas_object(rows, index=False).to_numpy("<u8").tobytes()).hexdigest()
    report_text = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if REPORT.exists() and REPORT.read_text() != report_text:
        raise ValueError("Generated content differs from the pinned protocol manifest")
    if args.check and (not OUTPUT.exists() or not REPORT.exists()):
        raise FileNotFoundError("Run without --check to prepare the dataset")
    if OUTPUT.exists():
        pd.testing.assert_frame_equal(rows, pd.read_parquet(OUTPUT), check_exact=True)
    else:
        OUTPUT.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as tmp:
            path = Path(tmp) / OUTPUT.name
            rows.to_parquet(path, index=False, compression="zstd")
            pd.testing.assert_frame_equal(rows, pd.read_parquet(path), check_exact=True)
            path.chmod(0o600)
            path.replace(OUTPUT)
    if not REPORT.exists():
        REPORT.write_text(report_text)
    print(OUTPUT, sha(OUTPUT))
    print(report_text)


if __name__ == "__main__":
    main()
