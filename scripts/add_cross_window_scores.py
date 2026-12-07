#!/usr/bin/env python
"""Add the H4c hierarchical cross-window arms (B / B + EXT) to the P4 score table.

Each arm directory holds d_val.parquet + d_test.parquet (beatmap_id, d); the
per-chart score is the union of the two disjoint chart sets.  Columns:

  B, B_ext                1M pair-view checkpoints (level-1 a20d top-4 FT,
                          level-2 cross-window Transformer)
  B_300k, B_ext_300k      300k snapshots

Higher = harder, NaN outside val/test, matching the existing contract.

The two columns belong to *different comparison groups* and must not be read
against each other's reference:

  B        no external features  -> compare with C / D / T_conv (content only)
  B_ext    ext5 end to end       -> compare with D_ext5 (post-hoc ext5) and with
                                    B (the ext gain)

Scores are added as-is; the post-hoc ext5 control (B + post-hoc ext5) is fitted
separately with scripts/add_external_arms.py --base-col B.

Also patches scores_meta.json (arms + coverage_by_split + cross_window block).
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
    "B": "results/d2v_e1_e3/h4c/a20d/1m/B/s1",
    "B_ext": "results/d2v_e1_e3/h4c/a20d/1m/B_ext/s1",
    "B_300k": "results/d2v_e1_e3/h4c/a20d/300k/B/s1",
    "B_ext_300k": "results/d2v_e1_e3/h4c/a20d/300k/B_ext/s1",
}
TRAIN_META = {
    "B": "results/d2v_e1_e3/runs_meta/h4c/a20d/train/B/s1/metrics.json",
    "B_ext": "results/d2v_e1_e3/runs_meta/h4c/a20d/train/B_ext/s1/metrics.json",
}
EXT_STATUS = {
    "B": "none",
    "B_300k": "none",
    "B_ext": "end_to_end_ext5",
    "B_ext_300k": "end_to_end_ext5",
}


def arm_scores(rel: str):
    d = ROOT / rel
    val = pd.read_parquet(d / "d_val.parquet")
    test = pd.read_parquet(d / "d_test.parquet")
    both = pd.concat([val, test], ignore_index=True)
    if both.beatmap_id.duplicated().any():
        raise SystemExit("%s: duplicate beatmap_id across d_val/d_test" % rel)
    if not both.d.notna().all():
        raise SystemExit("%s: NaN d" % rel)
    metrics = {}
    mp = d / "score_metrics.json"
    if mp.exists():
        metrics = json.loads(mp.read_text())
    return both.set_index("beatmap_id")["d"], len(val), len(test), metrics


def patch_meta(path: Path, sizes: dict, extra: dict) -> None:
    if not path.exists():
        return
    meta = json.loads(path.read_text())
    meta.setdefault("arms", {})
    meta.setdefault("coverage_by_split", {})
    for col, rel in ARMS.items():
        n_val, n_test = sizes[col]
        meta["arms"][col] = {"dir": rel, "n_val_charts": n_val,
                             "n_test_charts": n_test,
                             "ext": EXT_STATUS[col]}
        for split, n in (("train", 0), ("val", n_val), ("test", n_test)):
            meta["coverage_by_split"].setdefault(split, {})[col] = n
    meta["cross_window"] = {
        "builder": "scripts/add_cross_window_scores.py",
        "plan": "docs/plans/2026-11-28_hierarchical_cross_window_plan.md",
        "design": (
            "level 1 = a20d 20ch 16 s window encoder (same as C/D), fine-tuned "
            "with --freeze topk --unfreeze-blocks 4; level 2 = 2-layer 512d/8head "
            "pre-norm Transformer over the window vectors + [CLS] + sinusoidal "
            "16 s-window index PE; chart vector = level-2 [CLS]; K=4 train "
            "windows / <=24 eval windows; same 1M pair views, BT loss, seed 0, "
            "H4c s1 split as D"),
        "variants": {
            "B": "no external features (content only)",
            "B_ext": "ext5 (msd, sunny, log_n, od, log_len) as one EXT token + "
                     "zero-init linear head skip, train-only z-score, trained end "
                     "to end; NOT comparable to B's no-ext reference",
        },
        "comparison_groups": {
            "no_ext": ["C", "D", "T_conv", "B"],
            "ext": ["D_ext5", "B_ext", "B_posthoc_ext5"],
        },
        "level2_params": 6307840,
        "level2_params_ext": 6312455,
        "runs": extra["runs"],
        "arms": {col: {"dir": rel, "n_val_charts": sizes[col][0],
                       "n_test_charts": sizes[col][1], "ext": EXT_STATUS[col]}
                 for col, rel in ARMS.items()},
    }
    path.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--out", default=str(BASE))
    ap.add_argument("--meta", default=str(META))
    ap.add_argument("--only", default="",
                    help="comma list of columns to add (default: all)")
    args = ap.parse_args()
    base = pd.read_parquet(args.base)
    if base.beatmap_id.duplicated().any():
        raise SystemExit("base scores.parquet has duplicate beatmap_id")
    wanted = {c for c in args.only.split(",") if c} or set(ARMS)
    sizes, metrics = {}, {}
    for col, rel in ARMS.items():
        if col not in wanted:
            continue
        s, n_val, n_test, m = arm_scores(rel)
        sizes[col] = (n_val, n_test)
        metrics[col] = m
        base[col] = base.beatmap_id.map(s)
        print("%-12s scored %5d charts (val %d / test %d) coverage %s"
              % (col, len(s), n_val, n_test, m.get("coverage_mean")))
    out = Path(args.out)
    base.to_parquet(out, index=False)
    print("wrote %s shape=%s" % (out, base.shape))
    runs = {}
    for col, rel in TRAIN_META.items():
        p = ROOT / rel
        if p.exists():
            d = json.loads(p.read_text())
            runs[col] = {k: d.get(k) for k in
                         ("steps", "pair_views", "bad_batches", "elapsed_sec",
                          "level2_params")}
    patch_meta(Path(args.meta), sizes, {"runs": runs})
    print("patched %s" % args.meta)


if __name__ == "__main__":
    main()
