#!/usr/bin/env python3
"""Extract frozen per-block chart states for the E3 order experiment.

A chart is cut into non-overlapping 30 s blocks *inside* each manifest segment
(a segment is a continuous slice; blocks never cross segment boundaries).
Every block is encoded independently by the frozen encoder, so its positional
encoding starts at zero ("block-local PE reset") and the block vector contains
no information about where the block sits in the chart:

  vec = sum_i p_i h_i / sum_i p_i        (judgement-weighted block mean, dim)
  mass = sum_i p_i                       (judgement mass)
  ntok = number of encoder tokens (1500 for a full 30 s block)

The residual tail of every segment (n_tokens % 1500 tokens) is kept as its own
block; a segment shorter than 30 s yields a single tail block.  Blocks are
stored in true chart order (segment_idx, block_idx); the first/last flags mark
the chart head and chart tail and are visible to both residual heads.

Output (per split): blocks_{split}.npz with
  ids int64[N] (chart id per block, chart-contiguous, chart order = sorted id)
  vec float16[N, dim]      mass float32[N]     ntok int32[N]
  seg int16[N]             block_idx int16[N]  start_frame int32[N]
  end_frame int32[N]       first bool[N]       last bool[N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.charts import ChartStore  # noqa: E402
from d2v_main.config import load_config  # noqa: E402
from dcr.full_chart_data import build_roll, judgement_mass  # noqa: E402
from dcr.full_chart_encoder import FullChartModel  # noqa: E402
from extract_full_chart_embed import ARMS  # noqa: E402
from step2_chart_encoder import ChartCache  # noqa: E402

BLOCK_TOKENS = 1500  # 30 s at 50 Hz
BLOCK_FRAMES = 3000  # 30 s at 100 Hz


def log(msg):
    print("[fc-blk] " + str(msg), flush=True)


def segment_blocks(row):
    """Split one manifest segment into (start_frame, end_frame, index) blocks."""
    sf, ef = int(row.start_frame), int(row.end_frame)
    n = int(row.n_tokens)
    nfull = max(0, n // BLOCK_TOKENS)
    out = []
    for k in range(nfull):
        s = sf + k * BLOCK_FRAMES
        out.append((s, min(s + BLOCK_FRAMES, ef), k))
    rem_frames = ef - (sf + nfull * BLOCK_FRAMES)
    if rem_frames > 0:
        out.append((sf + nfull * BLOCK_FRAMES, ef, nfull))
    return out


def build_rows(man):
    rows = []
    man = man.sort_values(["beatmap_id", "segment_idx"]).reset_index(drop=True)
    for bid, grp in man.groupby("beatmap_id", sort=True):
        grp = grp.sort_values("segment_idx")
        blocks = []
        for _, r in grp.iterrows():
            for s, e, k in segment_blocks(r):
                if e <= s:
                    continue
                blocks.append({"beatmap_id": int(bid), "split": str(r.split),
                               "segment_idx": int(r.segment_idx), "block_idx": int(k),
                               "start_frame": int(s), "end_frame": int(e)})
        if not blocks:
            continue
        for i, b in enumerate(blocks):
            b["first"] = i == 0
            b["last"] = i == len(blocks) - 1
        rows.extend(blocks)
    return pd.DataFrame(rows)


class BlockDataset(Dataset):
    def __init__(self, rows, spec, frame_hz, sigma_ms):
        self.rows = rows.reset_index(drop=True)
        ids = sorted(int(x) for x in self.rows.beatmap_id.unique())
        self.store = ChartStore(ROOT / "data/osu_cache", ids=ids)
        self.cache = ChartCache(self.store, frame_hz, 800, sigma_ms, 100, spec=spec)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        bid = int(r.beatmap_id)
        sf, ef = int(r.start_frame), int(r.end_frame)
        x = build_roll(self.cache, bid, sf, ef)
        if x is None:
            x = np.zeros((self.cache.spec.n_channels, 2), np.float32)
            ef = sf + 2
        nt = int((x.shape[1] + 1) // 2)
        events, _ = self.cache.get(bid)
        p = judgement_mass(events, nt, start_frame=sf, end_frame=ef)
        return {"x": torch.from_numpy(x), "valid": int(nt), "p": torch.from_numpy(p),
                "bid": bid, "seg": int(r.segment_idx), "block_idx": int(r.block_idx),
                "start": sf, "end": ef, "first": bool(r.first), "last": bool(r.last)}


def collate(batch):
    max_frames = max(int(b["x"].shape[1]) for b in batch)
    max_tokens = (max_frames + 1) // 2
    max_frames = 2 * max_tokens
    c = int(batch[0]["x"].shape[0])
    x = torch.zeros(len(batch), c, max_frames, dtype=torch.float32)
    p = torch.zeros(len(batch), max_tokens, dtype=torch.float32)
    valid = torch.zeros(len(batch), dtype=torch.long)
    for i, b in enumerate(batch):
        f = int(b["x"].shape[1])
        x[i, :, :f] = b["x"]
        p[i, : b["p"].numel()] = b["p"]
        valid[i] = int(b["valid"])
    return {"x": x, "p": p, "valid": valid,
            "bid": [b["bid"] for b in batch], "seg": [b["seg"] for b in batch],
            "block_idx": [b["block_idx"] for b in batch],
            "start": [b["start"] for b in batch], "end": [b["end"] for b in batch],
            "first": [b["first"] for b in batch], "last": [b["last"] for b in batch]}


def main():
    ap = argparse.ArgumentParser(description="extract frozen per-block chart states")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--upper-window", type=int, default=None)
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--config", type=Path,
                    default=ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--splits", default="train,val,test")
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arm = ck.get("args", {}).get("arm")
    if arm not in ARMS:
        raise SystemExit("checkpoint has no valid arm: " + repr(arm))
    cfg = load_config(args.config)
    spec = ChannelSpec.from_config(cfg)
    frame_hz = int(cfg["data"]["frame_hz"])
    sigma_ms = float(cfg["data"]["gaussian_sigma_ms"])
    pm = ARMS[arm]
    uw = args.upper_window
    if uw is None:
        uw = int(ck.get("args", {}).get("upper_window", 0) or 0)
    if uw <= 0:
        uw = 128
    model = FullChartModel(
        dim=pm["dim"], layers=pm["layers"], heads=pm["heads"],
        ff_mult=pm["ff_mult"], dropout=float(ck.get("args", {}).get("dropout", 0.1)),
        in_channels=spec.n_channels, conv_hidden=pm["conv_hidden"],
        max_frames=23000, local_layers=pm["local_layers"],
        window=128, upper_window=uw,
        global_tokens=pm["global_tokens"],
        global_feedback=pm["global_feedback"],
    )
    model.load_state_dict(ck["model"])
    model.to(args.device).eval()
    dim = int(pm["dim"])
    log("ckpt=%s arm=%s step=%s window=%s upper=%s dim=%s" % (
        args.ckpt, arm, ck.get("step"), model.window, model.upper_window, dim))

    man = pd.read_parquet(args.manifest)
    want = [x.strip() for x in args.splits.split(",") if x.strip()]
    man = man[man.split.isin(want)].copy()
    if args.limit_charts:
        keep = set(sorted(man.beatmap_id.unique())[: args.limit_charts])
        man = man[man.beatmap_id.isin(keep)]
    rows = build_rows(man)
    log("blocks=%d charts=%d splits=%s" % (
        len(rows), rows.beatmap_id.nunique(), rows.groupby("split").size().to_dict()))
    ds = BlockDataset(rows, spec, frame_hz, sigma_ms)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True,
                        collate_fn=collate, drop_last=False, persistent_workers=False)

    keys = ["bid", "seg", "block_idx", "start", "end", "first", "last"]
    rec = {k: [] for k in keys}
    vec_chunks, mass_chunks, ntok_chunks = [], [], []
    t0 = time.time()
    seen = 0
    for bi, batch in enumerate(loader):
        x = batch["x"].to(args.device, non_blocking=True)
        p = batch["p"].to(args.device)
        valid = batch["valid"].to(args.device)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=torch.device(args.device).type == "cuda"):
                h, _, _ = model.forward_student(x, valid, None)
            h = h.float()
            p = p.float()
            v = torch.arange(h.shape[1], device=h.device)[None, :] < valid[:, None]
            wsum = (h * p.unsqueeze(-1)).sum(dim=1)
            psum = p.sum(dim=1)
            mean = (h * v.unsqueeze(-1)).sum(dim=1) / v.sum(dim=1, keepdim=True).clamp_min(1)
            vec = torch.where((psum > 0)[:, None],
                              wsum / psum.clamp_min(1e-9)[:, None], mean)
        vec_chunks.append(vec.to("cpu", dtype=torch.float16).numpy())
        mass_chunks.append(psum.cpu().numpy().astype(np.float32))
        ntok_chunks.append(valid.cpu().numpy().astype(np.int32))
        for k in keys:
            rec[k].extend(batch[k])
        seen += len(batch["bid"])
        if (bi + 1) % 100 == 0:
            el = time.time() - t0
            log("batch=%d/%d blocks=%d %.1f/s eta=%.0fs" % (
                bi + 1, len(loader), seen, seen / max(el, 1e-9),
                el * (len(loader) - bi - 1) / (bi + 1)))
    vec = np.concatenate(vec_chunks)
    meta = {k: np.asarray(rec[k]) for k in keys}
    ids = meta.pop("bid").astype(np.int64)
    mass = np.concatenate(mass_chunks)
    ntok = np.concatenate(ntok_chunks)
    split_arr = rows.split.to_numpy()
    for split in sorted(want):
        sel = split_arr == split
        if not sel.any():
            continue
        payload = {
            "ids": ids[sel],
            "vec": vec[sel],
            "mass": mass[sel],
            "ntok": ntok[sel],
            "seg": meta["seg"][sel].astype(np.int16),
            "block_idx": meta["block_idx"][sel].astype(np.int16),
            "start_frame": meta["start"][sel].astype(np.int32),
            "end_frame": meta["end"][sel].astype(np.int32),
            "first": meta["first"][sel].astype(bool),
            "last": meta["last"][sel].astype(bool),
        }
        np.savez_compressed(out / ("blocks_" + split + ".npz"), **payload)
        log("wrote %s: blocks=%d charts=%d dim=%d" % (
            split, int(sel.sum()), len(np.unique(payload["ids"])), payload["vec"].shape[1]))
    info = {
        "ckpt": str(args.ckpt), "arm": arm, "step": ck.get("step"),
        "window": int(model.window), "upper_window": int(model.upper_window),
        "block_tokens": BLOCK_TOKENS, "block_frames": BLOCK_FRAMES,
        "splits": want, "blocks": int(len(vec)),
        "charts": int(rows.beatmap_id.nunique()),
        "elapsed_s": round(time.time() - t0, 1), "device": str(args.device),
        "torch": torch.__version__,
        "note": "blocks encoded independently (block-local PE reset); "
                "vec = judgement-weighted token mean inside the block",
    }
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + chr(10))
    log("DONE blocks=%d elapsed=%.1fs" % (len(vec), time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



