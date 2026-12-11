#!/usr/bin/env python3
"""Window-length / full-attention FLOPs ledger for the fixed180 D300k pipeline.

Answers: for an audio-style data2vec encoder with full (all-to-all) self
attention in every layer, how much compute does a window of length L cost,
per window and over the fixed180 cohort, and how does 60 s compare with 16 s?

Conventions (same as docs/plans/2026-12-03_full_chart_sparse_attention.md):
  * one multiply-add = 2 FLOPs;
  * per Transformer layer, forward = 24*n*d^2 + 4*d*n^2 FLOPs, where the second
    term is the attention core with P = n^2 pairs (2*d FLOPs per pair).

Model (the D300k encoder, i.e. data2vec_main audio-style a20d):
  20-ch 100 Hz piano roll -> 3x Conv1d (k=5, total stride 2) -> sinusoidal PE
  -> 12 pre-norm Transformer layers, d=512, 8 heads, FFN=2048 (ff_mult 4)
  -> LayerNorm.  Every layer is full bidirectional attention
  (nn.TransformerEncoderLayer with no src_mask), so the attention pair count is
  P = n^2 for n = ceil(T/2) tokens.

Forward FLOPs for one window of L seconds (T = 100*L input frames, n = ceil(T/2)):
  stem   = 2 * (20*256*5 + 256*256*5 + 256*512*5/2) * T
  layer  = 8*n*d^2 (QKVO proj) + 4*d*n^2 (QK^T + AV) + 16*n*d^2 (FFN)
  total  = stem + 12*layer
Softmax, GELU, LayerNorm, residual adds and bias terms are <5% and excluded
(the plan quotes the analytic value as a lower bound).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]

# ---- model constants that define the FLOPs formula -------------------------
FRAME_HZ = 100
TOKEN_HZ = 50            # conv stem stride 2
DIM = 512
LAYERS = 12
HEADS = 8
FF = 4 * DIM
CONV_IN = 20
CONV_HID = 256
CONV_K = 5
MAX_FRAMES = 4096        # ckpt positional-encoding buffer (tokens)

# ---- measured throughput calibration --------------------------------------
# Archived D300k 16 s extraction (.tmp_shared/f180/d300k_bld/manifest.json):
# one shard encoded 39,288 windows in 10,130.8 s with 10 OMP threads on the
# 96-core CPU host  ->  303.7 GFLOP/s per shard (analytic-FLOPs basis).
MEASURED_16S_GDPS_SHARD = 303.7
# Local 8-thread CPU benchmark of this checkout (2026-12-10), fp32:
#   16 s, batch 8 windows: 45 GFLOP/s;  60 s, batch 1-2 windows: 68-80 GFLOP/s.
MEASURED_LOCAL_16S_GDPS = 45.0
MEASURED_LOCAL_60S_GDPS = 74.0


def windows_for(n_frames: int, window_sec: float, cap: int = 0) -> int:
    """Non-overlapping window count, matching charts.window_starts + max_windows."""
    w = int(round(window_sec * FRAME_HZ))
    n = max(1, math.ceil(int(n_frames) / w))
    return min(n, cap) if cap and cap > 0 else n


def window_flops(window_sec: float) -> dict:
    """Analytic forward FLOPs for one window, with the attention/linear split."""
    T = int(round(window_sec * FRAME_HZ))
    n = (T + 1) // 2                       # == model t_out for this input
    stem = 2.0 * (CONV_IN * CONV_HID * CONV_K
                  + CONV_HID * CONV_HID * CONV_K
                  + CONV_HID * DIM * CONV_K / 2.0) * T
    attn = 4.0 * DIM * n * n               # P = n^2 pairs, 2*d FLOPs/pair
    proj = 8.0 * n * DIM * DIM
    ffn = 16.0 * n * DIM * DIM
    per_layer = attn + proj + ffn
    total = stem + LAYERS * per_layer
    return {
        "window_sec": window_sec, "frames": T, "tokens": n,
        "stem_gflop": stem / 1e9,
        "attn_gflop": LAYERS * attn / 1e9,
        "proj_gflop": LAYERS * proj / 1e9,
        "ffn_gflop": LAYERS * ffn / 1e9,
        "total_gflop": total / 1e9,
        "attn_share": LAYERS * attn / total,
        "per_second_gflop": total / window_sec / 1e9,
        "fits_max_frames": n <= MAX_FRAMES,
    }


def cohort_table(df: pd.DataFrame, window_sec: float, cap: int) -> dict:
    """Window counts, coverage and forward FLOPs per split for one (L, cap)."""
    w = int(round(window_sec * FRAME_HZ))
    out = {"window_sec": window_sec, "cap": int(cap), "splits": {}}
    tot = dict(charts=0, windows=0, padded_frames=0, valid_frames=0,
               truncated_frames=0)
    wf = window_flops(window_sec)
    for split, g in df.groupby("split"):
        nf = g.n_frames.to_numpy(np.int64)
        nw = np.array([windows_for(x, window_sec, cap) for x in nf], np.int64)
        padded = int(nw.sum()) * w
        valid = 0
        for x, k in zip(nf, nw):
            for j in range(int(k)):
                valid += int(min(w, x - j * w))
        truncated = int(nf.sum()) - valid
        flops = float(nw.sum()) * wf["total_gflop"] * 1e9
        row = dict(charts=int(len(nf)), windows=int(nw.sum()),
                   padded_frames=padded, valid_frames=int(valid),
                   truncated_frames=truncated,
                   coverage=float(valid / max(1, int(nf.sum()))),
                   window_gflop=wf["total_gflop"],
                   forward_pflops=flops / 1e15,
                   attention_pflops=float(nw.sum()) * wf["attn_gflop"] / 1e6,
                   mean_windows_per_chart=float(nw.mean()))
        out["splits"][split] = row
        for k in tot:
            tot[k] += row[k]
    out["totals"] = {
        "charts": tot["charts"], "windows": tot["windows"],
        "padded_frames": tot["padded_frames"],
        "valid_frames": tot["valid_frames"],
        "truncated_frames": tot["truncated_frames"],
        "coverage": float(tot["valid_frames"] / max(1, tot["valid_frames"] + tot["truncated_frames"])),
        "forward_pflops": sum(r["forward_pflops"] for r in out["splits"].values()),
        "attention_pflops": sum(r["attention_pflops"] for r in out["splits"].values()),
        "padded_frac": float((tot["padded_frames"] - tot["valid_frames"])
                             / max(1, tot["padded_frames"])),
        "windows_per_chart": float(tot["windows"] / max(1, tot["charts"])),
    }
    return out


def local_attention_flops(window_sec: float, radius_tokens: int) -> dict:
    """Hypothetical comparison: same window, sliding attention of radius r tokens.

    Pair count P = n*(2r+1) - r*(r+1) for n > r (both signs, self pairs once).
    This is NOT the D300k architecture; it only brackets what full attention
    costs relative to a local-attention variant at the same window length.
    """
    w = window_flops(window_sec)
    n = w["tokens"]
    r = int(min(radius_tokens, n - 1))
    P = n * (2 * r + 1) - r * (r + 1)
    attn_layer = 4.0 * DIM * P
    per_layer = 24.0 * n * DIM * DIM + attn_layer
    total = w["stem_gflop"] * 1e9 + LAYERS * per_layer
    return {"window_sec": window_sec, "radius_tokens": r,
            "radius_sec": r / TOKEN_HZ, "pairs": P,
            "attn_gflop": LAYERS * attn_layer / 1e9,
            "total_gflop": total / 1e9,
            "full_attn_gflop": w["attn_gflop"],
            "full_total_gflop": w["total_gflop"],
            "attn_saving": w["attn_gflop"] / (LAYERS * attn_layer / 1e9),
            "total_saving": w["total_gflop"] / (total / 1e9)}


def cohort_multi(df: pd.DataFrame, caps: dict, window_sec: float) -> dict:
    """Per-split window caps (0 = uncapped), as in the final 60 s protocol."""
    w = int(round(window_sec * FRAME_HZ))
    wf = window_flops(window_sec)
    out = {"window_sec": window_sec,
           "caps": {str(k): int(v) for k, v in caps.items()}, "splits": {}}
    tot_windows = tot_valid = tot_frames = tot_charts = 0
    for split, g in df.groupby("split"):
        cap = int(caps.get(str(split), 0))
        nf = g.n_frames.to_numpy(np.int64)
        nw = np.array([windows_for(x, window_sec, cap) for x in nf], np.int64)
        valid = 0
        for x, k in zip(nf, nw):
            for j in range(int(k)):
                valid += int(min(w, x - j * w))
        tot_windows += int(nw.sum()); tot_valid += valid
        tot_frames += int(nf.sum()); tot_charts += int(len(nf))
        out["splits"][str(split)] = dict(
            charts=int(len(nf)), windows=int(nw.sum()),
            coverage=float(valid / max(1, int(nf.sum()))),
            forward_pflops=float(nw.sum()) * wf["total_gflop"] / 1e6,
            attention_pflops=float(nw.sum()) * wf["attn_gflop"] / 1e6,
            mean_windows_per_chart=float(nw.mean()))
    out["totals"] = dict(
        charts=tot_charts, windows=tot_windows,
        coverage=float(tot_valid / max(1, tot_frames)),
        forward_pflops=sum(r["forward_pflops"] for r in out["splits"].values()),
        attention_pflops=sum(r["attention_pflops"] for r in out["splits"].values()))
    return out


def plan_budget() -> dict:
    """Training budgets of the final 60 s single-seed plan (a20d/D300k recipe)."""
    wf = window_flops(60.0)
    ssl_steps, ssl_batch = 15940, 16          # 12,767 charts / 16 x 20 epochs
    d_steps, d_windows = 7198, 96             # 300k pair views; 24 charts x 4 windows
    ssl_windows = ssl_steps * ssl_batch
    d_windows_total = d_steps * d_windows
    attn_per_window = wf["attn_gflop"]
    # fwd+bwd through top-4 blocks only for D: fwd + 2*(4/12)*fwd
    d_per_window = wf["total_gflop"] * (1.0 + 2.0 * 4.0 / LAYERS)
    d_attn_per_window = attn_per_window * (1.0 + 2.0 * 4.0 / LAYERS)
    return {
        "ssl_60s": dict(steps=ssl_steps, windows_per_step=ssl_batch,
                        windows=ssl_windows,
                        forward_pflops=ssl_windows * wf["total_gflop"] / 1e6,
                        train_pflops=4.0 * ssl_windows * wf["total_gflop"] / 1e6,
                        attention_pflops=4.0 * ssl_windows * attn_per_window / 1e6),
        "d_finetune_60s": dict(steps=d_steps, windows_per_step=d_windows,
                               windows=d_windows_total,
                               per_window_gflop=d_per_window,
                               train_pflops=d_windows_total * d_per_window / 1e6,
                               attention_pflops=d_windows_total
                               * d_attn_per_window / 1e6),
    }


def dense_whole_chart(df: pd.DataFrame, max_seconds: float | None = None) -> dict:
    """Reference: ONE dense-attention forward over each whole chart (no windows)."""
    rows = []
    for _, r in df.iterrows():
        nf = int(r.n_frames)
        if max_seconds is not None and nf > max_seconds * FRAME_HZ:
            continue
        T = nf
        n = (T + 1) // 2
        stem = 2.0 * (CONV_IN * CONV_HID * CONV_K + CONV_HID * CONV_HID * CONV_K
                      + CONV_HID * DIM * CONV_K / 2.0) * T
        attn = 4.0 * DIM * n * n
        per_layer = 24.0 * n * DIM * DIM + attn
        total = stem + LAYERS * per_layer
        rows.append((int(r.beatmap_id), str(r.split), nf, n, total, LAYERS * attn))
    d = pd.DataFrame(rows, columns=["beatmap_id", "split", "n_frames", "tokens",
                                    "flops", "attn_flops"])
    out = {"max_seconds": max_seconds, "charts": int(len(d)),
           "charts_excluded": int(len(df) - len(d)),
           "tokens_p90": float(np.percentile(d.tokens, 90)) if len(d) else None,
           "tokens_max": int(d.tokens.max()) if len(d) else 0,
           "forward_pflops": float(d.flops.sum() / 1e15),
           "attention_pflops": float(d.attn_flops.sum() / 1e15),
           "per_split": {}}
    for split, g in d.groupby("split"):
        out["per_split"][split] = dict(charts=int(len(g)),
                                       forward_pflops=float(g.flops.sum() / 1e15))
    return out


def training_ledger(arms: dict) -> dict:
    """Forward/backward budgets for the two encoder-stage options."""
    wf16 = window_flops(16.0)["total_gflop"] * 1e9
    wf60 = window_flops(60.0)["total_gflop"] * 1e9
    out = {}

    # (a) data2vec SSL continue-pretraining: 1 random window per chart per epoch.
    pretrain_charts = 12300              # fixed180 pretrain-fit charts (radius docs)
    out["ssl_pretrain"] = {}
    for label, wf in (("16s", wf16), ("60s", wf60)):
        fwd = pretrain_charts * wf
        epoch = 4.0 * fwd                # teacher fwd + student fwd + 2x fwd bwd
        out["ssl_pretrain"][label] = dict(
            windows_per_epoch=pretrain_charts,
            forward_pflops_epoch=fwd / 1e15,
            train_pflops_epoch=epoch / 1e15,
            train_pflops_10ep=10 * epoch / 1e15)
    out["ssl_pretrain"]["measured_anchor_16s_sec"] = 11551

    # (b) behaviour finetune (D300k recipe): frozen stem+8 blocks, top-4 blocks
    #     + head trainable.  24 unique charts per step; windows_per_chart=4 is
    #     the 16 s recipe, windows_per_chart=2 is the memory-safe 60 s variant.
    steps_300k, steps_1m = 7198, 24051
    charts_per_step = 24
    out["d_finetune"] = {}
    for label, wf in (("16s", wf16), ("60s", wf60)):
        per_window = wf + 2.0 * (4.0 / LAYERS) * wf     # bwd through top-4 only
        out["d_finetune"][label] = dict(
            per_window_forward_plus_bwd_pflops=per_window / 1e15)
        for wpc in (4, 2):
            per_step = charts_per_step * wpc * per_window
            out["d_finetune"][label][f"windows_per_chart_{wpc}"] = dict(
                per_step_pflops=per_step / 1e15,
                pflops_300k=steps_300k * per_step / 1e15,
                pflops_1m=steps_1m * per_step / 1e15)
    out["d_finetune"]["measured_anchor_16s_sec_1m"] = 9291
    out["d_finetune"]["measured_anchor_16s_sec_300k"] = round(
        9291 * steps_300k / steps_1m, 1)

    # (c) one full forward scoring pass over the cohort at max_windows=24.
    out["score_pass"] = {name: arm["totals"]["forward_pflops"]
                         for name, arm in arms.items()}
    return out


def wallclock(pflops: float, gdps_per_shard: float, shards: int) -> dict:
    sec = pflops * 1e15 / (gdps_per_shard * 1e9 * shards)
    return {"shards": shards, "gflops_per_shard": gdps_per_shard,
            "seconds": sec, "hours": sec / 3600}


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---:"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-frames", type=Path,
                    default=REPO / "results/fixed180_60s/n_frames.parquet")
    ap.add_argument("--out-json", type=Path,
                    default=REPO / "results/fixed180_60s/flops_budget.json")
    ap.add_argument("--out-md", type=Path,
                    default=REPO / "results/fixed180_60s/flops_budget.md")
    args = ap.parse_args()
    df = pd.read_parquet(args.n_frames)
    df["split"] = df["split"].astype(str)

    window_rows = []
    per_window = []
    for L in (8, 16, 30, 60, 90, 120):
        w = window_flops(L)
        per_window.append(w)
        window_rows.append([
            f"{L}", w["frames"], w["tokens"],
            f"{w['stem_gflop']:.2f}", f"{w['proj_gflop']:.1f}",
            f"{w['attn_gflop']:.1f}", f"{w['ffn_gflop']:.1f}",
            f"{w['total_gflop']:.2f}", f"{100*w['attn_share']:.1f}%",
            f"{w['per_second_gflop']:.2f}",
            "yes" if w["fits_max_frames"] else "no (extend PE)",
        ])

    arms = {}
    for name, (L, cap) in {
        "16s_cap24": (16, 24),
        "16s_uncapped": (16, 0),
        "30s_cap24": (30, 24),
        "60s_cap6": (60, 6),
        "60s_cap24": (60, 24),
        "120s_cap24": (120, 24),
    }.items():
        arms[name] = cohort_table(df, L, cap)

    dense_500 = dense_whole_chart(df, max_seconds=500)
    dense_all = dense_whole_chart(df, max_seconds=None)
    local = {r: local_attention_flops(60.0, r) for r in (128, 256, 512, 1024)}
    plan_arms = {
        "60s_plan": cohort_multi(df, {"train": 7, "val": 0, "test": 0}, 60.0),
        "16s_baseline_uncapped": cohort_multi(df, {"train": 24, "val": 0, "test": 0}, 16.0),
    }
    ledger = {
        "model": dict(dim=DIM, layers=LAYERS, heads=HEADS, ff=FF,
                      frame_hz=FRAME_HZ, token_hz=TOKEN_HZ,
                      max_frames_tokens=MAX_FRAMES),
        "conventions": {
            "flop": "1 multiply-add = 2 FLOPs",
            "layer_forward": "24*n*d^2 + 4*d*n^2 with P=n^2 attention pairs",
            "stem": "2*(20*256*5 + 256*256*5 + 256*512*5/2)*T",
            "excluded": "softmax/GELU/LayerNorm/residual/bias (<5%)",
            "bwd": "~2x forward; top-4-block finetune = fwd + 2*(4/12)*fwd",
            "ssl_train": "teacher fwd + student fwd + bwd = 4x forward",
        },
        "calibration": {
            "gflops_per_10thread_shard_16s": MEASURED_16S_GDPS_SHARD,
            "source": ".tmp_shared/f180/d300k_bld/manifest.json "
                      "(39,288 windows / 10,130.8 s, 10 OMP threads)",
            "local_8thread_16s_gflops": MEASURED_LOCAL_16S_GDPS,
            "local_8thread_60s_gflops": MEASURED_LOCAL_60S_GDPS,
        },
        "per_window": per_window,
        "arms": arms,
        "dense_whole_chart_500s": dense_500,
        "dense_whole_chart_all": dense_all,
        "local_attention_60s": local,
        "plan": {"arms": plan_arms, "budget": plan_budget()},
        "training": training_ledger(arms),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    # ---- final 60 s single-seed plan tables ---------------------------------
    plan_rows = []
    for name, a in plan_arms.items():
        t = a["totals"]
        plan_rows.append([name, f"{a['window_sec']:.0f}",
                          str(a["caps"]), f"{t['windows']:,}",
                          f"{100*t['coverage']:.2f}%",
                          f"{t['forward_pflops']:.2f}",
                          f"{t['attention_pflops']:.2f}"])
    plan_split_rows = []
    for split in ("train", "val", "test"):
        r = plan_arms["60s_plan"]["splits"][split]
        plan_split_rows.append([split, str(r["charts"]), f"{r['windows']:,}",
                                f"{100*r['coverage']:.2f}%",
                                f"{r['forward_pflops']:.2f}",
                                f"{r['attention_pflops']:.2f}"])
    pb = plan_budget()
    plan_train_rows = [
        ["SSL 60 s", str(pb["ssl_60s"]["steps"]), f"{pb['ssl_60s']['windows']:,}",
         f"{pb['ssl_60s']['forward_pflops']:.1f}",
         f"{pb['ssl_60s']['train_pflops']:.1f}",
         f"{pb['ssl_60s']['attention_pflops']:.1f}"],
        ["D finetune 60 s", str(pb["d_finetune_60s"]["steps"]),
         f"{pb['d_finetune_60s']['windows']:,}", "-",
         f"{pb['d_finetune_60s']['train_pflops']:.1f}",
         f"{pb['d_finetune_60s']['attention_pflops']:.1f}"],
    ]
    args.out_json.write_text(json.dumps(ledger, indent=1) + "\n")

    arm_rows = []
    for name, a in arms.items():
        t = a["totals"]
        wc = wallclock(t["forward_pflops"], MEASURED_16S_GDPS_SHARD, 4)
        arm_rows.append([
            name, f"{a['window_sec']}", "uncapped" if a["cap"] == 0 else a["cap"],
            f"{t['windows']:,}", f"{t['padded_frames']/1e6:.1f} M",
            f"{100*t['coverage']:.1f}%",
            f"{t['forward_pflops']:.2f}",
            f"{t['attention_pflops']:.2f}",
            f"{100*t['padded_frac']:.1f}%",
            f"{wc['hours']:.1f} h",
        ])
    per_split_rows = []
    for name in ("16s_cap24", "60s_cap24", "16s_uncapped"):
        a = arms[name]
        for split in ("train", "val", "test"):
            r = a["splits"][split]
            per_split_rows.append([
                name, split, f"{r['charts']:,}", f"{r['windows']:,}",
                f"{r['mean_windows_per_chart']:.2f}",
                f"{r['forward_pflops']:.2f}", f"{r['attention_pflops']:.2f}",
            ])
    ssl = ledger["training"]["ssl_pretrain"]
    train_rows = []
    for L in ("16s", "60s"):
        s = ssl[L]
        train_rows.append([
            f"SSL 继续预训练 {L}", f"{s['windows_per_epoch']:,}/epoch",
            f"{s['forward_pflops_epoch']:.2f}",
            f"{s['train_pflops_epoch']:.2f}",
            f"{s['train_pflops_10ep']:.1f}",
        ])
    d = ledger["training"]["d_finetune"]
    fin_rows = []
    for L in ("16s", "60s"):
        for wpc in (4, 2):
            s = d[L][f"windows_per_chart_{wpc}"]
            fin_rows.append([
                L, wpc, f"{d[L]['per_window_forward_plus_bwd_pflops']*1e6:.0f}",
                f"{s['per_step_pflops']:.3f}",
                f"{s['pflops_300k']:.1f}", f"{s['pflops_1m']:.1f}",
            ])

    parts = []
    parts.append("# fixed180 window-length / full-attention FLOPs ledger\n")
    parts.append("Generated by scripts/f180_window_flops.py. One multiply-add = "
                 "2 FLOPs. Model: 12 layers, d=512, 8 heads, FFN 2048, 100 Hz "
                 "input -> 50 Hz tokens, full bidirectional attention per window.\n")
    parts.append("## Per-window forward FLOPs (GFLOP)\n")
    parts.append(md_table(["window s", "input frames", "tokens n", "stem", "QKVO",
                           "attention", "FFN", "total", "attention share",
                           "GFLOP per input s", "within PE 4096"], window_rows))
    parts.append("\n## Cohort forward FLOPs (frozen D300k extraction)\n")
    parts.append(md_table(["arm", "window s", "cap", "windows", "padded frames",
                           "coverage", "forward PFLOP", "attention PFLOP",
                           "padding waste", "4x10-thread shards"], arm_rows))
    parts.append("\n### Per split (key arms)\n")
    parts.append(md_table(["arm", "split", "charts", "windows", "windows/chart",
                           "forward PFLOP", "attention PFLOP"], per_split_rows))
    parts.append("\n## Dense whole-chart single forward reference (no windows)\n")
    parts.append(f"- charts <= 500 s: {dense_500['charts']:,} charts, forward "
                 f"{dense_500['forward_pflops']:.2f} PFLOP of which attention "
                 f"{dense_500['attention_pflops']:.2f} PFLOP; tokens p90="
                 f"{dense_500['tokens_p90']:.0f}, max={dense_500['tokens_max']:,}.")
    parts.append(f"- all {dense_all['charts']:,} charts (long tail up to "
                 f"{dense_all['tokens_max']:,} tokens): forward "
                 f"{dense_all['forward_pflops']:.2f} PFLOP of which attention "
                 f"{dense_all['attention_pflops']:.2f} PFLOP.")
    parts.append("\n## 60 s window with local attention instead of full attention "
                 "(hypothetical, same encoder size)\n")
    local_rows = []
    for r, v in local.items():
        local_rows.append([f"{r}", f"{v['radius_sec']:.1f}",
                           f"{v['attn_gflop']:.1f}", f"{v['total_gflop']:.1f}",
                           f"{v['attn_saving']:.1f}x", f"{v['total_saving']:.2f}x"])
    parts.append(md_table(["radius tokens", "radius seconds", "attention GFLOP",
                           "total GFLOP", "attention saving",
                           "total saving"], local_rows))
    parts.append("\n## Final 60 s single-seed plan: extraction protocol\n")
    parts.append(md_table(["arm", "window s", "caps", "windows", "coverage",
                           "forward PFLOP", "attention PFLOP"], plan_rows))
    parts.append("\n### 60 s plan per split (train cap7, val/test uncapped)\n")
    parts.append(md_table(["split", "charts", "windows", "coverage",
                           "forward PFLOP", "attention PFLOP"], plan_split_rows))
    parts.append("\n### 60 s plan training budgets (a20d / D300k recipe)\n")
    parts.append(md_table(["stage", "steps", "windows", "forward PFLOP",
                           "train PFLOP", "attention PFLOP"], plan_train_rows))
    parts.append("\n## Training: forward + backward\n")
    parts.append(md_table(["stage", "windows/step", "forward PFLOP/epoch",
                           "train PFLOP/epoch", "10-epoch PFLOP"], train_rows))
    parts.append("\n### D behaviour finetune (24 charts x 4 windows/step, "
                 "backward through top-4 blocks)\n")
    parts.append(md_table(["arm", "windows/chart", "GFLOP/window fwd+bwd",
                           "PFLOP/step", "PFLOP at 300k views",
                           "PFLOP at 1M views"], fin_rows))
    parts.append(f"\nMeasured anchors: 16 s SSL 10 epochs = "
                 f"{ssl['measured_anchor_16s_sec']} s; 16 s D 1M views = "
                 f"{d['measured_anchor_16s_sec_1m']} s.")
    args.out_md.write_text("\n".join(parts) + "\n")
    print(json.dumps({k: round(v["totals"]["forward_pflops"], 2)
                      for k, v in arms.items()}, indent=1))
    print("wrote", args.out_json, args.out_md, flush=True)


if __name__ == "__main__":
    main()
