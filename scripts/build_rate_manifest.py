#!/usr/bin/env python3
"""Build the extended-epoch plan for L512 rate-augmented continued pretraining.

Reads the original-speed segment manifest (data/processed/full_chart_segments.parquet)
and writes every planned chart input for the three extended epochs:

  * every epoch feeds all 12,300 fit charts at 1.0x (the archived segments, unchanged);
  * each non-1.0x rate samples 6,150 charts (half the corpus) without replacement;
  * epochs 1 and 2 take the first / second half of one permutation, epoch 3 the
    first half of a new permutation, with
    np.random.SeedSequence([20261208, rate_pct, (epoch - 1) // 2]).

Segmentation is *not* recomputed.  A rate variant keeps the archived segment
boundaries of its chart divided by the rate, so every chart has the same
segment_idx/n_segments at every rate and the replay arm can reuse the identical
plan (--mode replay keeps the plan but sets the actual rate back to 100).
End frames are not clamped here; the dataset clamps to the transformed chart's
n_frames and the materialise step reports how often that bites.

Output columns: epoch, occurrence, beatmap_id, split, pretrain_split,
planned_rate_pct, rate_pct, segment_idx, n_segments, start_frame, end_frame,
n_frames_orig, n_tokens, n_tokens_orig.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SCHEDULE_SEED = 20261208
RATES = (90, 95, 105, 110)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan_ids(ids: np.ndarray, rate_pct: int, epoch: int) -> np.ndarray:
    """The 6,150-chart sample for one rate in one extended epoch."""
    rng = np.random.default_rng(
        np.random.SeedSequence([SCHEDULE_SEED, int(rate_pct), (int(epoch) - 1) // 2]))
    perm = rng.permutation(ids)
    half = len(perm) // 2
    if int(epoch) % 2 == 1:
        return perm[:half]
    return perm[half:half * 2]


def scale_frames(df: pd.DataFrame, rate_pct: int) -> tuple[np.ndarray, np.ndarray]:
    """Archived segment frames divided by the playback rate (no re-trim)."""
    r = float(rate_pct) / 100.0
    sf = np.rint(df.start_frame.to_numpy(dtype=np.float64) / r).astype(np.int64)
    ef = np.rint(df.end_frame.to_numpy(dtype=np.float64) / r).astype(np.int64)
    sf = np.maximum(sf, 0)
    ef = np.maximum(ef, sf + 2)
    return sf, ef


def make_rows(base: pd.DataFrame, epoch: int, rate_pct: int,
              planned: int) -> pd.DataFrame:
    out = base.copy()
    out.insert(0, "epoch", int(epoch))
    out.insert(1, "occurrence", np.arange(len(out), dtype=np.int64))
    out["planned_rate_pct"] = int(planned)
    out["rate_pct"] = int(rate_pct)
    out["n_tokens_orig"] = out["n_tokens"].astype(np.int64)
    out["n_frames_orig"] = out["n_frames"].astype(np.int64)
    if int(rate_pct) != 100:
        sf, ef = scale_frames(base, rate_pct)
        out["start_frame"] = sf
        out["end_frame"] = ef
        out["n_tokens"] = np.ceil((ef - sf) / 2.0).astype(np.int64)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data/processed/full_chart_rate_segments.parquet")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--mode", choices=("rate", "replay"), default="rate",
                    help="rate: feed each plan entry at its own rate; "
                         "replay: same plan, every input at 1.0x")
    ap.add_argument("--max-tokens", type=int, default=24000,
                    help="report how many planned segments exceed this token count")
    args = ap.parse_args()

    src = pd.read_parquet(args.manifest)
    fit = (src[src.pretrain_split == "fit"]
           .sort_values(["beatmap_id", "segment_idx"])
           .reset_index(drop=True))
    ids = np.array(sorted(fit.beatmap_id.unique()), dtype=np.int64)
    if len(ids) % 2:
        raise SystemExit(f"expected an even fit-chart count, got {len(ids)}")
    if fit.n_tokens.sum() != 90053214:
        raise SystemExit(f"fit tokens {int(fit.n_tokens.sum())} != 90053214; "
                         "refusing to build a plan on a different corpus")

    frames = []
    summary = {"schedule_seed": SCHEDULE_SEED, "mode": args.mode,
               "manifest": str(args.manifest), "manifest_sha256": sha256(args.manifest),
               "fit_charts": int(len(ids)), "fit_segments": int(len(fit)),
               "fit_tokens": int(fit.n_tokens.sum()), "epochs": {}} 
    for epoch in range(1, args.epochs + 1):
        rows_1x = make_rows(fit, epoch, 100, 100)
        parts = [rows_1x]
        ep = {"1.0": {"charts": int(len(ids)), "segments": int(len(rows_1x)),
                      "tokens": int(rows_1x.n_tokens.sum())}}
        for rate in RATES:
            pick = plan_ids(ids, rate, epoch)
            sub = (fit[fit.beatmap_id.isin(set(int(x) for x in pick))]
                   .sort_values(["beatmap_id", "segment_idx"]).reset_index(drop=True))
            actual = 100 if args.mode == "replay" else rate
            rows = make_rows(sub, epoch, actual, rate)
            parts.append(rows)
            ep[str(rate / 100)] = {
                "planned_rate_pct": int(rate), "actual_rate_pct": int(actual),
                "charts": int(len(pick)), "segments": int(len(rows)),
                "tokens": int(rows.n_tokens.sum()),
                "max_tokens": int(rows.n_tokens.max())}
        epoch_df = pd.concat(parts, ignore_index=True)
        frames.append(epoch_df)
        ep["epoch_segments"] = int(len(epoch_df))
        ep["epoch_tokens"] = int(epoch_df.n_tokens.sum())
        ep["epoch_chart_inputs"] = int(len(ids) + 4 * (len(ids) // 2))
        summary["epochs"][str(epoch)] = ep

    out = pd.concat(frames, ignore_index=True)
    cols = ["epoch", "occurrence", "beatmap_id", "split", "pretrain_split",
            "planned_rate_pct", "rate_pct", "segment_idx", "n_segments",
            "start_frame", "end_frame", "n_frames_orig", "n_tokens", "n_tokens_orig"]
    missing = [c for c in cols if c not in out.columns]
    if missing:
        raise SystemExit(f"missing columns {missing}")
    out = out[cols]
    out.to_parquet(args.out, index=False)

    n_over = int((out.n_tokens > args.max_tokens).sum())
    summary["output"] = str(args.out)
    summary["output_sha256"] = sha256(args.out)
    summary["rows"] = int(len(out))
    summary["tokens"] = int(out.n_tokens.sum())
    summary["segments"] = int(len(out))
    summary["cumulative_tokens_from_ep10"] = int(900532140 + out.n_tokens.sum())
    summary["rows_over_max_tokens"] = n_over
    summary["max_tokens"] = int(out.n_tokens.max())
    summary["max_tokens_seen"] = int(args.max_tokens)
    if n_over:
        summary["rows_over_max_tokens_by_rate"] = (
            out[out.n_tokens > args.max_tokens].rate_pct.value_counts().to_dict())
    side = args.out.with_suffix(".summary.json")
    side.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print(f"[rate-manifest] mode={args.mode} rows={len(out)} tokens={out.n_tokens.sum()}")
    for e, ep in summary["epochs"].items():
        print(f"[rate-manifest] epoch={e} segments={ep['epoch_segments']} "
              f"tokens={ep['epoch_tokens']} " +
              " ".join(f"{k}={v['tokens']}" for k, v in ep.items() if isinstance(v, dict)))
    print(f"[rate-manifest] wrote {args.out} (+ summary) max_tokens={summary['max_tokens']} "
          f"over_{args.max_tokens}={n_over}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
