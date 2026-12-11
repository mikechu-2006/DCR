#!/usr/bin/env python3
"""Score charts with one branch of a DCR checkpoint bundle.

The HuggingFace bundle stores one encoder per branch and five fitted
`head_s*/head_p2.pt` readouts.  This script applies those heads to the
per-window encoder features, aggregates with the note-onset-weighted
quadratic mean used for the report, and averages the five chart scores.

Example:

    python scripts/score_hf_branch.py \
        --bundle runs/hf-dcr-staging --branch ft16 \
        --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
        --split test --limit-charts 2 --out /tmp/ft16-scores.csv

To score arbitrary charts, put `<beatmap_id>.osu` files in a directory and
pass `--osu-dir DIR --ids 123,456`.  The output is the branch score before the
metadata stack and probability calibration used for the final report table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data2vec_main"))
sys.path.insert(0, str(REPO / "scripts"))

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.charts import ChartStore  # noqa: E402
from d2v_main.checkpoint import load_model_state_expanded  # noqa: E402
from d2v_main.model import Data2VecModel  # noqa: E402
from fit_charthead_lp import chart_scores  # noqa: E402
from step2_chart_encoder import ChartCache, ChartHead
from embed_pretrained_windows import extract_split  # noqa: E402

HEADS = tuple(f"head_s{seed}/head_p2.pt" for seed in range(5))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_ids(args) -> list[int]:
    if args.ids:
        candidate = Path(args.ids)
        if candidate.is_file():
            values = [line.strip() for line in candidate.read_text().splitlines()]
        else:
            values = args.ids.split(",")
        return sorted({int(value) for value in values if value.strip()})
    if args.split_table:
        frame = pd.read_parquet(args.split_table)
        if "split" not in frame.columns:
            raise SystemExit(f"{args.split_table}: missing split column")
        frame = frame[frame.split == args.split]
        return sorted(frame.beatmap_id.astype(int).unique().tolist())
    osu_dir = Path(args.osu_dir)
    return sorted(int(path.stem) for path in osu_dir.glob("*.osu") if path.stem.isdigit())


def score_branch(bundle, branch, osu_dir, ids, device, batch_windows=4,
                 max_windows=0, hid=0, dropout=None, verify_manifest=False):
    branch_dir = bundle / branch
    encoder = branch_dir / "encoder.pt"
    heads = [branch_dir / name for name in HEADS]
    missing = [str(path.relative_to(bundle)) for path in (encoder, *heads) if not path.is_file()]
    if missing:
        detail = ""
        manifest = bundle / "manifest.json"
        if manifest.is_file():
            listed = json.loads(manifest.read_text()).get("missing", [])
            if listed:
                detail = " Manifest missing: " + ", ".join(listed)
        raise SystemExit(
            f"Branch {branch!r} is incomplete; missing {', '.join(missing)}.{detail}"
        )

    if batch_windows <= 0 or max_windows < 0:
        raise ValueError("batch_windows must be positive and max_windows nonnegative")
    if verify_manifest:
        inventory = json.loads((bundle / "manifest.json").read_text())["files"]
        for path in (encoder, *heads):
            entry = inventory.get(path.relative_to(bundle).as_posix())
            if not entry or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
                raise ValueError(f"{path} does not match the model bundle manifest")
    checkpoint = torch.load(encoder, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("cfg")
    if not cfg:
        raise SystemExit(f"{encoder}: missing cfg")
    ck_args = checkpoint.get("args") or {}
    model = Data2VecModel(cfg)
    load_model_state_expanded(model, checkpoint, expand=False)
    del checkpoint
    model.to(device).eval()

    spec = ChannelSpec.from_config(cfg)
    frame_hz = int(cfg["data"]["frame_hz"])
    window_frames = int(round(float(cfg["data"]["window_sec"]) * frame_hz))
    store = ChartStore(osu_dir, ids=ids)
    present = set(store.ids)
    absent = sorted(set(ids) - present)
    if absent:
        raise SystemExit(f"Missing {len(absent)} .osu files under {osu_dir}: {absent[:10]}")
    cache = ChartCache(store, frame_hz, window_frames,
                       float(cfg["data"]["gaussian_sigma_ms"]),
                       int(round(float(cfg["data"]["min_valid_sec"]) * frame_hz)),
                       spec=spec, max_entries=64)

    hid = int(hid or ck_args.get("hid") or 256)
    dropout = float(dropout if dropout is not None else ck_args.get("dropout", 0.1))
    readers = []
    for path in heads:
        head_ck = torch.load(path, map_location="cpu", weights_only=False)
        head = ChartHead(int(cfg["model"]["dim"]), hid, dropout)
        head.load_state_dict(head_ck["head"], strict=True)
        head.to(device).eval()
        readers.append((head, float(head_ck["power"]), head_ck.get("legacy_scale")))

    rows = []
    with torch.inference_mode():
        for offset in range(0, len(ids), 32):
            batch = ids[offset:offset + 32]
            u, p, ptr, chart_ids, _ = extract_split(
                model, cache, batch, max_windows, device, batch_windows=batch_windows,
            )
            features = torch.from_numpy(u.astype(np.float32)).to(device)
            note_counts = torch.from_numpy(p).to(device)
            window_chart = torch.arange(len(chart_ids), device=device).repeat_interleave(
                torch.from_numpy(np.diff(ptr)).to(device)
            )
            scores = np.stack([
                chart_scores(head, features, note_counts, window_chart, power,
                             len(chart_ids), scale).cpu().numpy()
                for head, power, scale in readers
            ], axis=1)
            for chart_id, n_windows, per_head in zip(chart_ids, np.diff(ptr), scores):
                rows.append({
                    "beatmap_id": int(chart_id),
                    "score": float(np.mean(per_head, dtype=np.float64)),
                    "n_windows": int(n_windows),
                    "head_scores": ";".join(f"{value:.9g}" for value in per_head),
                })
            print(f"[{branch}] {len(rows)}/{len(ids)} charts", flush=True)
    return pd.DataFrame(rows), {
        "branch": branch, "window_sec": window_frames / frame_hz, "frame_hz": frame_hz,
        "max_windows": max_windows, "charts": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True,
                        help="checkpoint bundle root containing <branch>/encoder.pt")
    parser.add_argument("--branch", default="ft16")
    parser.add_argument("--osu-dir", type=Path, default=REPO / "data/osu_cache")
    parser.add_argument("--ids", default="", help="comma-separated ids, or a file with one id per line")
    parser.add_argument("--split-table", type=Path, default=None,
                        help="optional parquet with beatmap_id and split columns")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit-charts", type=int, default=0)
    parser.add_argument("--max-windows", type=int, default=0,
                        help="per-chart cap; 0 uses every window, as in the report")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hid", type=int, default=0,
                        help="head hidden width; 0 reads the encoder args (256 in the bundle)")
    parser.add_argument("--dropout", type=float, default=None,
                        help="head dropout; default reads the encoder args (0.1 in the bundle)")
    parser.add_argument("--batch-windows", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True, help="output CSV")
    args = parser.parse_args()

    bundle = args.bundle
    ids = read_ids(args)
    if args.limit_charts:
        ids = ids[: args.limit_charts]
    if not ids:
        raise SystemExit("No chart ids selected")


    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu or install CUDA-enabled PyTorch")
    scores, metadata = score_branch(
        bundle, args.branch, args.osu_dir, ids, device, args.batch_windows,
        args.max_windows, args.hid, args.dropout,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out, index=False)
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {len(scores)} charts to {args.out}")


if __name__ == "__main__":
    main()
