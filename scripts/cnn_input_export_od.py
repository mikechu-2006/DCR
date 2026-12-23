"""Export chart OD for CNN P4 train/validation only. No outcomes are loaded."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_data as data  # noqa: E402
from dcr.cnn_history_train import digest, save_file  # noqa: E402

META = data.SPLIT.with_name("beatmap_meta_full.csv")
RATE_MARKER = r"(?i)(?:\d[.,]\d{1,2}x|x\d[.,]\d{1,2})"


def read_od(path, checksum):
    raw = path.read_bytes()
    if hashlib.md5(raw, usedforsecurity=False).hexdigest() != checksum:
        raise ValueError(f"{path}: unexpected chart version")
    sections = re.split(rb"(?m)^[ \t]*\[Difficulty\][ \t]*\r?$", raw)
    if len(sections) != 2:
        raise ValueError(f"{path}: expected one Difficulty section")
    body = re.split(rb"(?m)^[ \t]*\[", sections[1], maxsplit=1)[0]
    values = re.findall(rb"(?m)^[ \t]*OverallDifficulty[ \t]*:([^\r\n]*)", body)
    if len(values) != 1 or not 0 <= (od := float(values[0])) <= 10:
        raise ValueError(f"{path}: missing, ambiguous or invalid OD")
    return od


def audit(rows, charts):
    # Each segment of n records has n*(n-1)/2 pairs, each with weight 2/(n-1).
    od = rows.beatmap_id.map(charts.od)
    n = od.groupby(rows.player_id).transform("size")
    k = od.groupby([rows.player_id, od]).transform("size")
    varied = n-k
    valid = n > 1
    rate = charts[charts.version.str.contains(RATE_MARKER, na=False)]
    rate_sets = rate.groupby("beatmapset_id").od
    return dict(charts=len(charts), mean=charts.od.mean(), std=charts.od.std(ddof=0),
                variance=charts.od.var(ddof=0), distinct=charts.od.nunique(),
                zeros=int((charts.od == 0).sum()), quantiles=charts.od.quantile([0, .25, .5, .75, 1]).tolist(),
                top_counts=charts.od.value_counts().head(5).to_dict(),
                varied_sets=int(charts.groupby("beatmapset_id").od.nunique().gt(1).sum()),
                rate_name_candidates=len(rate), multi_rate_sets=int(rate_sets.size().gt(1).sum()),
                varied_rate_sets=int(rate_sets.nunique().gt(1).sum()),
                pairs=int((n-1).sum() // 2), different_od_pairs=int(varied.sum() // 2),
                different_od_weight_share=float((varied[valid] / (n[valid]-1)).mean()))


def main():
    info = json.loads(data.SPLIT_INFO.read_text())
    index = json.loads((data.CACHE_DIR / "index.json").read_text())
    if digest(data.SPLIT) != index["split_sha256"]:
        raise ValueError("Mismatched CNN P4 split/cache")
    for path in (META, data.MANIFEST):
        if digest(path) != info["sources"][str(path.relative_to(data.ROOT))]:
            raise ValueError(f"{path}: unrecognized metadata or manifest")
    rows = pd.read_parquet(data.SPLIT, columns=["beatmap_id", "split", "player_id"],
                           filters=[("split", "in", ["train", "val"])])
    charts = rows[["beatmap_id", "split"]].drop_duplicates().set_index("beatmap_id", verify_integrity=True).sort_index()
    manifest = pd.read_csv(data.MANIFEST).set_index("beatmap_id", verify_integrity=True)
    meta = pd.read_csv(META).set_index("beatmap_id", verify_integrity=True).loc[charts.index]
    charts["checksum"] = manifest.loc[charts.index, "checksum"]
    if not charts.checksum.equals(meta.checksum):
        raise ValueError("Metadata and chart versions disagree")
    # Keep the file's own OD, including zero and explicit rate variants. Never impute.
    charts["od"] = [read_od(data.OSU_DIR / f"{bid}.osu", checksum) for bid, checksum in charts.checksum.items()]
    np.testing.assert_allclose(charts.od, meta.diff_overall, atol=1e-6, rtol=0)
    for part in ("train", "val"):
        subset = charts[charts.split == part]
        stats = audit(rows[rows.split == part], subset.join(meta[["version", "beatmapset_id"]]))
        if any(stats[key] != info["coverage"][part][key] for key in ("charts", "pairs")):
            raise ValueError(f"Unexpected {part} coverage")
        print(part, json.dumps(stats))
    out = data.RUN_DIR / "input_od.csv"
    save_file(out, lambda path: charts[["checksum", "od", "split"]].to_csv(path))
    print(out, digest(out))


if __name__ == "__main__":
    main()
