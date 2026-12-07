#!/usr/bin/env python
"""Add the H4c standard-Transformer arms (T_conv / T_patch) to the P4 score table.

Each arm directory holds d_val.parquet + d_test.parquet (beatmap_id, d); the
per-chart score is the union of the two disjoint chart sets.  Columns:
  T_conv, T_patch            1M pair-view checkpoints
  T_conv_300k, T_patch_300k  300k snapshots
Higher = harder, NaN outside val/test, matching the existing contract.

Also patches scores_meta.json (arms + coverage_by_split + std_patch block) so a
rerun of make_full_p4_scores.py followed by this script is self-contained.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/unified/full_p4_s1/scores.parquet"
META = ROOT / "results/unified/full_p4_s1/scores_meta.json"
ARMS = {
    "T_conv": "results/d2v_e1_e3/h4c/a20d/1m/T_conv/s1",
    "T_patch": "results/d2v_e1_e3/h4c/a20d/1m/T_patch/s1",
    "T_conv_300k": "results/d2v_e1_e3/h4c/a20d/300k/T_conv/s1",
    "T_patch_300k": "results/d2v_e1_e3/h4c/a20d/300k/T_patch/s1",
}
TRAIN_META = {
    "T_conv": "results/d2v_e1_e3/runs_meta/h4c/a20d/train/T_conv/s1/metrics.json",
    "T_patch": "results/d2v_e1_e3/runs_meta/h4c/a20d/train/T_patch/s1/metrics.json",
}


def arm_scores(rel: str) -> tuple[pd.Series, int, int]:
    d = ROOT / rel
    val = pd.read_parquet(d / "d_val.parquet")
    test = pd.read_parquet(d / "d_test.parquet")
    both = pd.concat([val, test], ignore_index=True)
    if both.beatmap_id.duplicated().any():
        raise SystemExit(f"{rel}: duplicate beatmap_id across d_val/d_test")
    if not both.d.notna().all():
        raise SystemExit(f"{rel}: NaN d")
    return both.set_index("beatmap_id")["d"], len(val), len(test)


def patch_meta(path: Path, sizes: dict[str, tuple[int, int]]) -> None:
    if not path.exists():
        return
    meta = json.loads(path.read_text())
    meta.setdefault("arms", {})
    meta.setdefault("coverage_by_split", {})
    for col, rel in ARMS.items():
        n_val, n_test = sizes[col]
        meta["arms"][col] = {"dir": rel, "n_val_charts": n_val, "n_test_charts": n_test}
        for split, n in (("train", 0), ("val", n_val), ("test", n_test)):
            meta["coverage_by_split"].setdefault(split, {})[col] = n
    run = {}
    for col, rel in TRAIN_META.items():
        p = ROOT / rel
        if p.exists():
            d = json.loads(p.read_text())
            run[col] = {"steps": d.get("steps"), "pair_views": d.get("pair_views"),
                        "bad_batches": d.get("bad_batches")}
    meta["std_patch"] = {
        "builder": "scripts/add_std_patch_scores.py",
        "design": ("20ch random-init full-FT arms; T_conv = 3-conv a20d stem, "
                   "T_patch = non-overlapping 2-frame Linear(40->512)+LayerNorm; "
                   "trunk/PE/pool/head/BT identical; trunk_init_seed=0; "
                   "1M pair views, 300k snapshots; single model seed 0 on H4c s1."),
        "params": {"T_conv_stem_plus_trunk": 38840320, "T_patch_stem_plus_trunk": 37851648},
        "runs": run,
        "arms": {col: {"dir": rel, "n_val_charts": sizes[col][0], "n_test_charts": sizes[col][1]}
                 for col, rel in ARMS.items()},
    }
    path.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--out", default=str(BASE))
    ap.add_argument("--meta", default=str(META))
    args = ap.parse_args()
    base = pd.read_parquet(args.base)
    if base.beatmap_id.duplicated().any():
        raise SystemExit("base scores.parquet has duplicate beatmap_id")
    sizes = {}
    for col, rel in ARMS.items():
        s, n_val, n_test = arm_scores(rel)
        sizes[col] = (n_val, n_test)
        base[col] = base.beatmap_id.map(s)
        print(f"{col:14s} scored {len(s):5d} charts (val {n_val} / test {n_test})")
    out = Path(args.out)
    base.to_parquet(out, index=False)
    print(f"wrote {out} shape={base.shape}")
    patch_meta(Path(args.meta), sizes)
    print(f"patched {args.meta}")


if __name__ == "__main__":
    main()
