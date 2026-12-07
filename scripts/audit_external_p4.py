#!/usr/bin/env python
"""Feasibility audit for running external rhythm-game models on full P4 (H4c s1).

Checks, without training or inference:
  * GOCT (Yi et al., ISMIR 2023 LBD): chart-generator, not a difficulty predictor.
    Dataset overlap with the 1,362 H4c test charts, audio availability, checkpoint.
  * Franks et al. (StepMania ordinal difficulty): parser/domain, checkpoint/data,
    output granularity, dependencies.
  * The P4 score contract each external model would have to satisfy.

Writes results/external_p4/audit.json and prints a compact summary.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/external_p4/audit.json"
GOCT = ROOT / "external/goct_ismir2023"
FRANKS = ROOT / "external/stepmania_difficulty"
SPLIT = ROOT / "data/processed/step1_h4c_s1.parquet"
META = ROOT / "data/processed/beatmap_meta_full.csv"


def goct_audit() -> dict:
    rows = []
    for split in ("train", "valid", "test"):
        p = GOCT / "data" / f"{split}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for k in d:
            m = re.search(r"/beatmap/(\d+)/(.+?)\.osu\.json$", k)
            if not m:
                continue
            set_id = int(m.group(1))
            fn = m.group(2)
            ver = fn.rsplit("[", 1)[-1].rstrip("]") if "[" in fn else ""
            rows.append((split, set_id, ver, fn))
    g = pd.DataFrame(rows, columns=["goct_split", "beatmapset_id", "version", "filename"])
    h4 = pd.read_parquet(SPLIT)
    meta = pd.read_csv(META)
    test_ids = set(h4[h4.split == "test"].beatmap_id.unique())
    test = meta[meta.beatmap_id.isin(test_ids)][["beatmap_id", "beatmapset_id", "version"]]
    matched = test.merge(g, on=["beatmapset_id", "version"], how="inner")
    by_split = matched.goct_split.value_counts().to_dict()
    ckpt = (GOCT / "ckpts").exists()
    audio = list((ROOT / "data").rglob("*.mp3")) + list((ROOT / "data").rglob("*.ogg")) + \
        list((ROOT / "data").rglob("*.wav"))
    return {
        "repo": str(GOCT.relative_to(ROOT)),
        "role": "audio-to-chart generator conditioned on target difficulty; no per-chart difficulty predictor",
        "dataset_charts": int(len(g)),
        "dataset_sets": int(g.beatmapset_id.nunique()),
        "dataset_splits": g.goct_split.value_counts().to_dict(),
        "h4c_test_charts": int(len(test)),
        "h4c_test_sets": int(test.beatmapset_id.nunique()),
        "h4c_test_set_overlap": int(len(set(test.beatmapset_id) & set(g.beatmapset_id))),
        "h4c_test_chart_overlap": int(matched.beatmap_id.nunique()),
        "h4c_test_chart_overlap_fraction": float(matched.beatmap_id.nunique() / len(test)),
        "h4c_test_overlap_by_goct_split": {k: int(v) for k, v in by_split.items()},
        "checkpoint_dir_present": bool(ckpt),
        "checkpoint_note": "README: ~300MB zip on Google Drive; not in repo",
        "audio_files_in_repo_data": int(len(audio)),
        "difficulty_output": None,
        "input": "mel spectrogram + tokenized chart prefix + fine_difficulty (input condition)",
        "hard_blockers": [
            "no per-chart difficulty output; model generates charts",
            "no audio for the 1,362 H4c test charts",
            "no checkpoints in repo (external 300MB link)",
            "~40GB h5 preprocessing pipeline / 30h",
            "402/1362 (29.5%) H4c test charts appear in GOCT data (leakage if used)",
        ],
        "_matched": matched.drop_duplicates(["beatmap_id", "goct_split"]),
    }


def franks_audit() -> dict:
    files = [p for p in FRANKS.rglob("*") if p.is_file() and ".git" not in p.parts]
    ckpts = [str(p.relative_to(ROOT)) for p in files
             if p.suffix.lower() in {".pt", ".pth", ".ckpt"}]
    sm = [str(p.relative_to(ROOT)) for p in files
          if p.suffix.lower() in {".sm", ".ssc"}]
    deps = {m: importlib.util.find_spec(m) is not None
            for m in ("torch", "simfile", "msdparser")}
    return {
        "repo": str(FRANKS.relative_to(ROOT)),
        "role": "StepMania dance-single ordinal difficulty estimator",
        "n_files": int(len(files)),
        "checkpoints": ckpts,
        "stepmania_charts": sm,
        "data_experiment_only": sorted(str(p.relative_to(ROOT)) for p in (FRANKS / "data").rglob("*") if p.is_file()),
        "deps_present": deps,
        "parser": "simfile + msdparser; requires .sm/.ssc with chart.stepstype == 'dance-single'",
        "output_granularity": "ordinal classes 1..20 (default output_classes=20); not continuous",
        "h4c_domain": "osu!mania 4K .osu columns, not StepMania arrows; no .osu parser",
        "hard_blockers": [
            "no pretrained checkpoint in repo",
            "no StepMania pack data or difficulty labels in repo",
            "StepMania-only parser and feature semantics (dance-single, jumps/stairs/rolls/mines)",
            "coarse ordinal output -> many ties when used as d",
            "simfile/msdparser not installed",
        ],
    }


def p4_contract() -> dict:
    h4 = pd.read_parquet(SPLIT)
    test = h4[h4.split == "test"]
    return {
        "split_table": str(SPLIT.relative_to(ROOT)),
        "test_charts": int(test.beatmap_id.nunique()),
        "test_rows": int(len(test)),
        "evaluated_records": 135601,
        "test_comparisons": 3517875,
        "calibration_split": "val",
        "calibration_comparisons": 408557,
        "required_score": "one float per H4c chart, higher = harder; beta fitted on val and frozen",
        "conventions": ["pair", "record", "macro"],
        "coverage_required": "report n_scored_test_charts / n_test_records / n_test_players",
    }


def main() -> None:
    goct = goct_audit()
    matched = goct.pop("_matched")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    overlap_csv = OUT.parent / "goct_h4c_test_overlap.csv"
    matched[["beatmap_id", "beatmapset_id", "version", "goct_split"]].to_csv(
        overlap_csv, index=False)
    goct["overlap_csv"] = str(overlap_csv.relative_to(ROOT))
    audit = {
        "generated_by": "scripts/audit_external_p4.py",
        "goct_yi_2023": goct,
        "franks_stepmania": franks_audit(),
        "p4_contract": p4_contract(),
    }
    OUT.write_text(json.dumps(audit, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(audit, indent=1, ensure_ascii=False))
    print(f"wrote {OUT} and {overlap_csv}")


if __name__ == "__main__":
    main()
