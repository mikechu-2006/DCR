#!/usr/bin/env python
"""Step 1 — pair-best cleaning with fixed-width player windows.

This is a variant of scripts/step1_pairbest.py.  The only difference is how a
player's timeline is segmented:

    fixed windows:  t0 = the player's first retained play
                    segment k = [t0 + k*W, t0 + (k+1)*W)

Every player is cut every W days even when the play history is continuous, so a
segment can never mix a player's form from years apart.  This is deliberately
different from --gap-days, which only cuts at empty gaps.

All downstream rules are the same as step1/pairbest:

    player floor -> fixed windows -> pair best -> n_plays floor
    -> max best ACC -> ACC floor -> pair-random/beatmap-random split

Usage:
    python scripts/step1_pairbest_fixed_window.py \
        --in data/processed/step0_full.parquet \
        --out data/processed/step1_full_pairbest_fixed180_a995.parquet \
        --window-days 180 --max-best-acc 0.995

Output columns match step1/pairbest: the 5 step0 columns + split +
player_id_base + player_seg + n_plays.  Segment 0 keeps the base player id;
later segments get fresh ids > max(base id).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step1_clean import COLS, load, split_rows  # noqa: E402
from step1_pairbest import EXTRA_COLS, OUT_COLS, best_per_pair  # noqa: E402

EPS = 1e-12


def assign_fixed_windows(df: pd.DataFrame, window_days: float):
    """Return (new_player_id, segment_index, info) for fixed-width windows."""
    n = len(df)
    base = df["player_id"].to_numpy(np.int64)
    bid = df["beatmap_id"].to_numpy(np.int64)
    pc = df["playcount_cur"].to_numpy(np.int64)
    ts = df["timestamp"].to_numpy().astype("datetime64[s]").astype(np.int64)

    order = np.lexsort((pc, bid, ts, base))
    base_s = base[order]
    ts_s = ts[order]

    # first retained play of every base player (rows are sorted by base, ts)
    first = np.r_[0, np.flatnonzero(base_s[1:] != base_s[:-1]) + 1]
    first_ts = ts_s[first]
    lengths = np.diff(np.r_[first, n])
    first_row = np.repeat(first_ts, lengths)
    seg_sorted = ((ts_s - first_row) // (float(window_days) * 86400.0)).astype(np.int32)

    seg = np.empty(n, dtype=np.int32)
    seg[order] = seg_sorted

    # Deterministic id map: (base, seg) -> new id.  Segment 0 keeps the original
    # id; later segments get max(base)+1, +2, ... in (base, seg) order.
    seg_max = int(seg_sorted.max()) if n else 0
    span = np.int64(seg_max + 1)
    keys = base * span + seg.astype(np.int64)
    codes, uniq = pd.factorize(keys, sort=True)
    ubase = (uniq // span).astype(np.int64)
    useg = (uniq % span).astype(np.int64)
    fresh = np.empty(uniq.size, dtype=np.int64)
    fresh[useg == 0] = ubase[useg == 0]
    next_id = int(base.max()) + 1
    for j in np.flatnonzero(useg > 0):
        fresh[j] = next_id
        next_id += 1
    pid_new = fresh[codes]

    # segment counts and exact-span check
    new_grp = np.r_[True, (base_s[1:] != base_s[:-1])
                    | (seg_sorted[1:] != seg_sorted[:-1])]
    gid = np.cumsum(new_grp) - 1
    lo = np.full(gid[-1] + 1, np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.full(gid[-1] + 1, np.iinfo(np.int64).min, dtype=np.int64)
    np.minimum.at(lo, gid, ts_s)
    np.maximum.at(hi, gid, ts_s)
    max_span_days = float((hi - lo).max() / 86400.0)

    ubase_counts = np.unique(ubase, return_counts=True)[1]
    info = {
        "order": order,
        "n_segments": int(uniq.size),
        "n_bases": int(ubase_counts.size),
        "n_split_players": int((ubase_counts > 1).sum()),
        "n_seg_extra": int(uniq.size - ubase_counts.size),
        "max_span_days": max_span_days,
        "segments_per_player_median": float(np.median(ubase_counts)),
        "segments_per_player_p90": float(np.quantile(ubase_counts, 0.90)),
        "segments_per_player_max": int(ubase_counts.max()),
    }
    return pid_new, seg, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="fixed")
    ap.add_argument("--window-days", type=float, default=180.0)
    ap.add_argument("--min-plays-per-player", type=int, default=20)
    ap.add_argument("--min-plays-per-pair", type=int, default=2)
    ap.add_argument("--max-best-acc", type=float, default=0.995)
    ap.add_argument("--acc-floor", type=float, default=0.90)
    ap.add_argument("--label-shift", type=float, default=0.0)
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--split-method", default="pair-random",
                    choices=["pair-random", "beatmap-random"])
    ap.add_argument("--split-seed", type=int, default=20260928)
    ap.add_argument("--no-csv", action="store_true")
    args = ap.parse_args()

    if args.window_days <= 0:
        raise SystemExit("--window-days must be > 0")
    if not 0.0 < args.max_best_acc <= 1.0:
        raise SystemExit("--max-best-acc must be in (0, 1]")
    if not 0.0 <= args.acc_floor < args.max_best_acc:
        raise SystemExit("--acc-floor must be in [0, --max-best-acc)")
    if not 0.0 < args.train_frac < 1.0:
        raise SystemExit("--train-frac must be in (0, 1)")

    t0 = time.time()
    src = Path(args.inp)
    out_pq = Path(args.out)
    if out_pq.suffix != ".parquet":
        out_pq = out_pq.with_suffix(".parquet")
    out_csv = out_pq.with_suffix(".csv")
    out_json = out_pq.with_suffix(".json")
    out_pq.parent.mkdir(parents=True, exist_ok=True)

    df_all = load(src)
    n_in = len(df_all)
    print(f"[fixed-window] in={src} rows={n_in:,} players={df_all.player_id.nunique():,} "
          f"beatmaps={df_all.beatmap_id.nunique():,}", flush=True)

    n_low_players = n_low_rows = 0
    df = df_all
    if args.min_plays_per_player > 0:
        plays = df_all.groupby("player_id", sort=False).size()
        low = plays.index[plays.to_numpy() < args.min_plays_per_player]
        n_low_players, n_low_rows = int(len(low)), int(plays.loc[low].sum())
        df = df_all[~df_all.player_id.isin(low)].reset_index(drop=True)
        print(f"[fixed-window] player floor: {n_low_players:,} players / "
              f"{n_low_rows:,} rows dropped", flush=True)
    if len(df) == 0:
        raise SystemExit("player floor dropped every row")

    if args.label_shift > 0:
        old_loss = df["loss"].to_numpy(np.float64)
        df["loss"] = np.log(np.exp(old_loss) + args.label_shift).astype(np.float32)

    base = df["player_id"].to_numpy(np.int64)
    pid, seg, ep = assign_fixed_windows(df, args.window_days)
    print(f"[fixed-window] {args.window_days:g}d -> {ep['n_segments']:,} segments "
          f"(+{ep['n_seg_extra']:,}), {ep['n_split_players']:,} / "
          f"{ep['n_bases']:,} players split; max span {ep['max_span_days']:.6f}d",
          flush=True)

    bp = best_per_pair(df, pid, args.min_plays_per_pair, args.max_best_acc,
                       args.acc_floor, args.label_shift)
    print(f"[fixed-window] pair best: {bp['n_pairs_after_epoch']:,} pairs -> "
          f"{bp['n_pairs_ge_min_plays']:,} with >= {args.min_plays_per_pair} plays "
          f"(singletons {bp['n_single_play_pairs']:,}); ACC drops "
          f"low={bp['n_low_acc_dropped']:,} high={bp['n_high_acc_dropped']:,}",
          flush=True)

    order = np.argsort(bp["best_idx"], kind="stable")
    keep_idx = bp["best_idx"][order]
    n_plays = bp["n_plays"][order]

    out = df.iloc[keep_idx].reset_index(drop=True)
    out["player_id"] = pid[keep_idx].astype(np.int64)
    out["player_id_base"] = base[keep_idx].astype(np.int64)
    out["player_seg"] = seg[keep_idx].astype(np.int32)
    out["n_plays"] = n_plays.astype(np.int64)
    is_test, split_info = split_rows(out, args.split_method, args.train_frac,
                                     args.split_seed)
    out["split"] = np.where(is_test, "test", "train")
    out = out[OUT_COLS]
    n_tr, n_te = int((~is_test).sum()), int(is_test.sum())
    print(f"[fixed-window] split: train {n_tr:,} / test {n_te:,} "
          f"({n_te / max(len(out), 1):.2%} test)", flush=True)

    acc = 1.0 + args.label_shift - np.exp(out["loss"].to_numpy(np.float64))
    checks = {
        "rows_nonempty": len(out) > 0,
        "one_row_per_player_beatmap": int(out.duplicated(["player_id", "beatmap_id"]).sum()) == 0,
        "min_plays_per_pair_enforced": bool((out["n_plays"] >= args.min_plays_per_pair).all()),
        "best_acc_at_or_below_max": bool((acc <= args.max_best_acc + 1e-9).all()),
        "min_acc_strictly_above_floor": bool((acc > args.acc_floor).all()),
        "fixed_window_span_lt_window": bool(ep["max_span_days"] < args.window_days + 1e-9),
        "split_labels_valid": bool(set(out["split"].unique()) <= {"train", "test"}),
        "player_ids_unique_per_base_segment": bool(
            out.groupby(["player_id_base", "player_seg"])["player_id"].nunique().max() == 1),
        "segment_zero_keeps_base_id": bool(
            (out.loc[out.player_seg == 0, "player_id"]
             == out.loc[out.player_seg == 0, "player_id_base"]).all()),
        "later_segments_get_fresh_ids": bool(
            (out.loc[out.player_seg > 0, "player_id"] > int(base.max())).all()),
        "loss_negative": bool((out["loss"] < 0).all()),
    }

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_pq, index=False)
    if not args.no_csv:
        out.to_csv(out_csv, index=False, date_format="%Y-%m-%d %H:%M:%S")

    report = {
        "tag": args.tag,
        "method": "pairbest_fixed_window",
        "input": str(src),
        "output_parquet": str(out_pq),
        "rules": {
            "window_days": args.window_days,
            "window_anchor": "each player's first retained play",
            "min_plays_per_player": args.min_plays_per_player,
            "min_plays_per_pair": args.min_plays_per_pair,
            "max_best_acc": args.max_best_acc,
            "acc_floor": args.acc_floor,
            "label_shift": args.label_shift,
            "split_method": args.split_method,
            "train_frac": args.train_frac,
            "split_seed": args.split_seed,
        },
        "funnel": {
            "step0_rows": n_in,
            "dropped_low_play_players": n_low_players,
            "dropped_low_play_rows": n_low_rows,
            "rows_after_player_floor": int(len(df)),
            "player_segments": ep["n_segments"],
            "players_split": ep["n_split_players"],
            "extra_segments": ep["n_seg_extra"],
            "max_segment_span_days": ep["max_span_days"],
            "segments_per_player_median": ep["segments_per_player_median"],
            "segments_per_player_p90": ep["segments_per_player_p90"],
            "segments_per_player_max": ep["segments_per_player_max"],
            "pairs_after_epoch": bp["n_pairs_after_epoch"],
            "pairs_below_min_plays": bp["n_pairs_below_min_plays"],
            "rows_below_min_plays": bp["n_rows_below_min_plays"],
            "single_play_pairs": bp["n_single_play_pairs"],
            "pairs_ge_min_plays": bp["n_pairs_ge_min_plays"],
            "rows_ge_min_plays": bp["n_rows_ge_min_plays"],
            "dropped_low_acc_pairs": bp["n_low_acc_dropped"],
            "dropped_high_acc_pairs": bp["n_high_acc_dropped"],
            "kept_pairs": int(len(out)),
            "train_rows": n_tr,
            "test_rows": n_te,
            "retained_frac": round(len(out) / n_in, 6),
            "pair_retention": round(len(out) / max(bp["n_pairs_after_epoch"], 1), 6),
        },
        "players": {
            "in": int(df_all.player_id.nunique()),
            "dropped_low_play": n_low_players,
            "segments": ep["n_segments"],
            "out": int(out.player_id.nunique()),
            "out_base_players": int(out.player_id_base.nunique()),
        },
        "beatmaps_out": int(out.beatmap_id.nunique()),
        "pairs_out": int(len(out)),
        "n_plays": {
            "min": int(out["n_plays"].min()),
            "median": float(out["n_plays"].median()),
            "mean": float(out["n_plays"].mean()),
            "p90": float(out["n_plays"].quantile(0.90)),
            "max": int(out["n_plays"].max()),
            "total": int(out["n_plays"].sum()),
        },
        "loss": {
            "mean": float(out["loss"].mean()), "sd": float(out["loss"].std()),
            "min": float(out["loss"].min()), "max": float(out["loss"].max()),
        },
        "acc": {
            "min": float(acc.min()), "median": float(np.median(acc)),
            "mean": float(acc.mean()), "max": float(acc.max()),
        },
        "split": split_info,
        "checks": checks,
        "seconds": round(time.time() - t0, 1),
    }
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    bad = [k for k, v in checks.items() if not v]
    print(f"[fixed-window] wrote {out_pq} ({out_pq.stat().st_size / 1e6:.1f} MB); "
          f"checks {len(checks) - len(bad)}/{len(checks)}" +
          (f" FAILED={bad}" if bad else ""), flush=True)
    if bad:
        raise SystemExit(f"post-condition failure: {bad}")


if __name__ == "__main__":
    main()
