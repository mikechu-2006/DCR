#!/usr/bin/env python3
"""Extract per-window frozen a20d embeddings on the fixed180 cohort.

For each non-overlapping window (length = data.window_sec of the checkpoint):
  e_w = mean over valid frames of encoder output (same as the D/probe path)
  u_w = l2(e_w)            # L2 moved before the linear head, as requested
  p_w = number of note onsets in the window (judgement count)

Saved per split as npz:
  u        (Nw, 512) float16
  p        (Nw,) float32
  ptr      (Nc+1,) int64   # window offsets per chart
  chart_ids (Nc,) int64

Per-split window caps: --max-windows-by-split train=7,val=0,test=0 (0 = no cap;
splits not listed fall back to --max-windows).  --batch-windows caps windows per
forward pass; at 60 s each window is 3,000 tokens, so attention memory grows
quadratically with the batch and 16 is a safe A800 setting.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data2vec_main"))
sys.path.insert(0, str(REPO / "scripts"))

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.charts import ChartStore, window_starts  # noqa: E402
from d2v_main.checkpoint import load_model_state_expanded  # noqa: E402
from d2v_main.model import Data2VecModel  # noqa: E402
from step2_chart_encoder import ChartCache, window_note_counts  # noqa: E402


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_plan(cache: ChartCache, chart_ids, cap: int):
    plans = []
    for c in chart_ids:
        events, n_frames = cache.get(c)
        starts = window_starts(n_frames, cache.window_frames)
        if cap > 0:
            starts = starts[:cap]
        if not starts:
            starts = [0]
        plans.append((c, events, starts))
    return plans


def extract_split(model, cache, chart_ids, cap, device, batch_charts=8, batch_windows=0):
    if not chart_ids:
        return (np.zeros((0, 512), np.float16), np.zeros((0,), np.float32),
                np.zeros((1,), np.int64), np.zeros((0,), np.int64), 0.0)
    if batch_windows <= 0:
        return extract_split_charts(model, cache, chart_ids, cap, device, batch_charts)
    return extract_split_windowed(model, cache, chart_ids, cap, device, batch_windows)


def extract_split_windowed(model, cache, chart_ids, cap, device, batch_windows):
    plans = split_plan(cache, chart_ids, cap)
    per_chart = {c: ([], []) for c, _, _ in plans}
    segments = []
    for c, events, starts in plans:
        for i in range(0, len(starts), batch_windows):
            segments.append((c, events, starts[i:i + batch_windows]))

    t0 = time.time()
    nb = 0

    def run_batch(buf):
        nonlocal nb
        xs, vs, wc, wn = [], [], [], []
        for slot, (c, events, starts) in enumerate(buf):
            x, v = cache.build(c, starts)
            xs.append(x); vs.append(v)
            wc.extend([slot] * len(starts))
            wn.append(window_note_counts(events, starts, cache.window_frames))
        x = torch.from_numpy(np.concatenate(xs)).to(device)
        v = torch.from_numpy(np.concatenate(vs)).to(device)
        p = torch.from_numpy(np.concatenate(wn)).to(device).float()
        t_out = (x.size(2) + 1) // 2
        vo = (v + 1) // 2
        vm = torch.arange(t_out, device=device)[None, :] < vo[:, None]
        with torch.no_grad():
            f, _ = model.forward_student(x, vm, None)
            f = torch.nan_to_num(f.float(), nan=0.0, posinf=1e4, neginf=-1e4)
            w = vm.float().unsqueeze(-1)
            e = (f * w).sum(1) / w.sum(1).clamp_min(1.0)
            u = torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float16)
        pc = p.cpu().numpy()
        wca = np.asarray(wc)
        for slot, (c, events, starts) in enumerate(buf):
            m = wca == slot
            per_chart[c][0].append(u[m])
            per_chart[c][1].append(pc[m])
        nb += 1
        if nb % 50 == 0:
            print("[win] batches=%d charts=%d/%d sec=%.1f"
                  % (nb, len(per_chart), len(plans), time.time() - t0), flush=True)

    buf, n = [], 0
    for seg in segments:
        if buf and n + len(seg[2]) > batch_windows:
            run_batch(buf)
            buf, n = [], 0
        buf.append(seg)
        n += len(seg[2])
    if buf:
        run_batch(buf)

    us, ps, ptr = [], [], [0]
    for c, _, _ in plans:
        u_list, p_list = per_chart[c]
        u = np.concatenate(u_list, axis=0)
        p = np.concatenate(p_list).astype(np.float32)
        us.append(u); ps.append(p); ptr.append(ptr[-1] + len(p))
    return (np.concatenate(us, axis=0), np.concatenate(ps),
            np.asarray(ptr, dtype=np.int64), np.asarray(chart_ids, dtype=np.int64),
            time.time() - t0)


def extract_split_charts(model, cache, chart_ids, cap, device, batch_charts=8):
    us, ps, ptr = [], [], [0]
    t0 = time.time()
    with torch.no_grad():
        for k in range(0, len(chart_ids), batch_charts):
            chunk = chart_ids[k:k + batch_charts]
            xs, valid, wc, wn = [], [], [], []
            nwin = []
            for c in chunk:
                events, n_frames = cache.get(c)
                starts = window_starts(n_frames, cache.window_frames)
                if cap > 0:
                    starts = starts[:cap]
                if not starts:
                    starts = [0]
                x, v = cache.build(c, starts)
                xs.append(x); valid.append(v)
                wc.extend([len(xs) - 1] * len(starts))
                wn.append(window_note_counts(events, starts, cache.window_frames))
                nwin.append(len(starts))
            x = torch.from_numpy(np.concatenate(xs)).to(device)
            v = torch.from_numpy(np.concatenate(valid)).to(device)
            p = torch.from_numpy(np.concatenate(wn)).to(device).float()
            t_out = (x.size(2) + 1) // 2
            vo = (v + 1) // 2
            vm = torch.arange(t_out, device=device)[None, :] < vo[:, None]
            f, _ = model.forward_student(x, vm, None)
            f = torch.nan_to_num(f.float(), nan=0.0, posinf=1e4, neginf=-1e4)
            w = vm.float().unsqueeze(-1)
            e = (f * w).sum(1) / w.sum(1).clamp_min(1.0)
            u = torch.nn.functional.normalize(e, dim=-1)
            us.append(u.cpu().numpy().astype(np.float16))
            ps.append(p.cpu().numpy())
            for cid, n in zip(chunk, nwin):
                ptr.append(ptr[-1] + n)
            if (k // batch_charts) % 50 == 0:
                print(f"[win] {k+len(chunk)}/{len(chart_ids)} charts "
                      f"windows={ptr[-1]} {time.time()-t0:.1f}s", flush=True)
    return (np.concatenate(us, axis=0), np.concatenate(ps, axis=0).astype(np.float32),
            np.asarray(ptr, dtype=np.int64), np.asarray(chart_ids, dtype=np.int64),
            time.time() - t0)


def parse_caps(spec: str) -> dict:
    caps = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        key, value = part.split("=", 1)
        caps[key.strip()] = int(value)
    return caps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path,
                    default=REPO / "runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt")
    ap.add_argument("--split-table", type=Path,
                    default=REPO / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--osu-dir", type=Path, default=REPO / "data/osu_cache")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-windows", type=int, default=24,
                    help="default per-split cap (0 = no cap)")
    ap.add_argument("--max-windows-by-split", default="",
                    help="e.g. train=7,val=0,test=0; overrides --max-windows per split")
    ap.add_argument("--window-sec", type=float, default=0.0,
                    help="override data.window_sec from the checkpoint (0 = use cfg)")
    ap.add_argument("--batch-charts", type=int, default=8)
    ap.add_argument("--batch-windows", type=int, default=0,
                    help="windows per forward pass (0 = legacy chart batching)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    caps = parse_caps(args.max_windows_by_split)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg")
    if not cfg:
        raise SystemExit("checkpoint has no cfg")
    if args.window_sec > 0:
        cfg = copy.deepcopy(cfg)
        cfg["data"]["window_sec"] = float(args.window_sec)
    window_frames = int(round(float(cfg["data"]["window_sec"]) * cfg["data"]["frame_hz"]))
    model = Data2VecModel(cfg)
    load_model_state_expanded(model, ck, expand=False)
    spec = ChannelSpec.from_config(cfg)
    model.to(device).eval()
    print(f"[win] ckpt={args.ckpt} step={ck.get('step')} device={device} "
          f"channels={spec.n_channels} window_sec={cfg['data']['window_sec']} "
          f"window_frames={window_frames} caps={caps or 'default'} "
          f"batch_windows={args.batch_windows}", flush=True)
    df = pd.read_parquet(args.split_table)
    store = ChartStore(args.osu_dir, ids=sorted(df.beatmap_id.astype(int).unique().tolist()))
    cache = ChartCache(store, int(cfg["data"]["frame_hz"]), window_frames,
                       float(cfg["data"]["gaussian_sigma_ms"]),
                       int(round(float(cfg["data"]["min_valid_sec"]) * cfg["data"]["frame_hz"])),
                       spec=spec)
    manifest = {"checkpoint": str(args.ckpt), "checkpoint_sha256": file_sha256(args.ckpt),
                "step": ck.get("step"), "window_sec": float(cfg["data"]["window_sec"]),
                "window_frames": window_frames,
                "max_windows": int(args.max_windows),
                "max_windows_by_split": caps,
                "batch_windows": int(args.batch_windows),
                "pooling": "per-window frame mean -> per-window L2 -> stored (head applied later)",
                "weighting": "p_w = note onset count per window", "splits": {}}
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        cap = int(caps.get(split, args.max_windows))
        ids = sorted(set(df.loc[df.split == split, "beatmap_id"].astype(int)) & set(store.ids))
        if args.num_shards > 1:
            ids = ids[args.shard_index::args.num_shards]
        if args.limit_charts:
            ids = ids[:args.limit_charts]
        u, p, ptr, cids, sec = extract_split(model, cache, ids, cap, device,
                                            args.batch_charts, args.batch_windows)
        tag = f"win_{split}.npz" if args.num_shards == 1 else f"win_{split}_shard{args.shard_index}.npz"
        np.savez_compressed(out / tag, u=u, p=p, ptr=ptr, chart_ids=cids)
        manifest["splits"][split] = {"charts": int(len(cids)), "windows": int(len(p)),
                                     "cap": int(cap), "sec": round(sec, 1)}
        print(f"[win] {split}: charts={len(cids)} windows={len(p)} cap={cap} sec={sec:.1f}",
              flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "DONE").write_text("DONE\n")
    print("[win] DONE", flush=True)


if __name__ == "__main__":
    main()
