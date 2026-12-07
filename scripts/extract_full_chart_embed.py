#!/usr/bin/env python3
"""Extract frozen full-chart embeddings and judgement-weighted chart vectors.

Primary chart vector: z_C = sum_i p_i h_i / sum_i p_i over chart tokens, where
p_i is the token's judgement mass (tap 1.0; hold head/tail 0.5 each).  For
sparse arms the mean of the 32 global tokens is saved separately as zg.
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
from step2_chart_encoder import ChartCache  # noqa: E402

ARMS = {
    "d256": dict(dim=256, layers=8, heads=8, ff_mult=4, conv_hidden=256,
                 local_layers=0, global_tokens=0, global_feedback=True),
    "s256g": dict(dim=256, layers=8, heads=8, ff_mult=4, conv_hidden=256,
                  local_layers=4, global_tokens=32, global_feedback=True),
    "s256l": dict(dim=256, layers=8, heads=8, ff_mult=4, conv_hidden=256,
                  local_layers=4, global_tokens=32, global_feedback=False),
    "s512g": dict(dim=512, layers=8, heads=8, ff_mult=4, conv_hidden=256,
                  local_layers=4, global_tokens=32, global_feedback=True),
    "s512l": dict(dim=512, layers=8, heads=8, ff_mult=4, conv_hidden=256,
                  local_layers=4, global_tokens=32, global_feedback=False),
}


def log(msg):
    print(f"[fc-embed] {msg}", flush=True)


class EmbDataset(Dataset):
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
        x = build_roll(self.cache, bid, int(r.start_frame), int(r.end_frame))
        events, _ = self.cache.get(bid)
        nt = int((x.shape[1] + 1) // 2)
        p = judgement_mass(events, nt, start_frame=int(r.start_frame),
                           end_frame=int(r.end_frame))
        return {"x": torch.from_numpy(x), "valid": int(nt),
                "p": torch.from_numpy(p), "bid": bid, "split": str(r.split),
                "seg": int(r.segment_idx), "start": int(r.start_frame),
                "end": int(r.end_frame)}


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
            "bid": [b["bid"] for b in batch], "split": [b["split"] for b in batch],
            "seg": [b["seg"] for b in batch], "start": [b["start"] for b in batch],
            "end": [b["end"] for b in batch], "max_tokens": max_tokens}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--upper-window", type=int, default=None,
                    help="override the checkpoint's upper-stack radius")
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--config", type=Path,
                    default=ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=4)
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
        raise SystemExit(f"checkpoint has no valid arm: {arm!r}")
    cfg = load_config(args.config)
    spec = ChannelSpec.from_config(cfg)
    frame_hz = int(cfg["data"]["frame_hz"])
    sigma_ms = float(cfg["data"]["gaussian_sigma_ms"])
    pm = ARMS[arm]
    upper_window = args.upper_window
    if upper_window is None:
        upper_window = int(ck.get("args", {}).get("upper_window", 0) or 0)
    if upper_window <= 0:
        upper_window = 128
    model = FullChartModel(
        dim=pm["dim"], layers=pm["layers"], heads=pm["heads"],
        ff_mult=pm["ff_mult"], dropout=float(ck.get("args", {}).get("dropout", 0.1)),
        in_channels=spec.n_channels, conv_hidden=pm["conv_hidden"],
        max_frames=23000, local_layers=pm["local_layers"],
        window=128, upper_window=upper_window,
        global_tokens=pm["global_tokens"],
        global_feedback=pm["global_feedback"],
    )
    model.load_state_dict(ck["model"])
    model.to(args.device).eval()
    log(f"ckpt={args.ckpt} arm={arm} step={ck.get('step')} mode={model.mode} "
        f"window={model.window} upper_window={model.upper_window}")

    man = pd.read_parquet(args.manifest)
    want = set(x.strip() for x in args.splits.split(",") if x.strip())
    man = man[man.split.isin(want)].copy()
    if args.limit_charts:
        keep = set(sorted(man.beatmap_id.unique())[: args.limit_charts])
        man = man[man.beatmap_id.isin(keep)]
    log(f"segments={len(man)} charts={man.beatmap_id.nunique()} splits={man.split.value_counts().to_dict()}")

    ds = EmbDataset(man, spec, frame_hz, sigma_ms)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True,
                        collate_fn=collate, drop_last=False)
    sums = {}
    counts = {}
    msums = {}
    mcounts = {}
    gsums = {}
    gcounts = {}
    t0 = time.time()
    seen = 0
    for bi, batch in enumerate(loader):
        x = batch["x"].to(args.device, non_blocking=True)
        p = batch["p"].to(args.device)
        valid = batch["valid"].to(args.device)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=torch.device(args.device).type == "cuda"):
                h, g, _ = model.forward_student(x, valid, None)
            h = h.float()
            p = p.float()
            v = torch.arange(h.shape[1], device=h.device)[None, :] < valid[:, None]
            # Raw (unnormalised) sums: normalisation happens once at chart level
            # so multi-segment charts are pooled over tokens, not over
            # per-segment unit vectors.
            wsum = (h * p.unsqueeze(-1)).sum(dim=1)
            psum = p.sum(dim=1).clamp_min(1e-9)
            msum = (h * v.unsqueeze(-1)).sum(dim=1)
            mcnt = valid.float()
            gv = g.float().mean(dim=1) if g is not None else None
        for j, bid in enumerate(batch["bid"]):
            bid = int(bid)
            sums[bid] = sums.get(bid, 0.0) + wsum[j].cpu().numpy()
            counts[bid] = counts.get(bid, 0.0) + float(psum[j])
            msums[bid] = msums.get(bid, 0.0) + msum[j].cpu().numpy()
            mcounts[bid] = mcounts.get(bid, 0.0) + float(mcnt[j])
            if gv is not None:
                gsums[bid] = gsums.get(bid, 0.0) + gv[j].cpu().numpy()
                gcounts[bid] = gcounts.get(bid, 0.0) + 1.0
        seen += len(batch["bid"])
        if (bi + 1) % 200 == 0:
            el = time.time() - t0
            log(f"batch={bi+1}/{len(loader)} segs={seen} {seen/max(el,1e-9):.1f}/s eta={el*(len(loader)-bi-1)/(bi+1):.0f}s")
    for split in sorted(want):
        ids = sorted(int(b) for b in man.loc[man.split == split, "beatmap_id"].unique())
        if not ids:
            log(f"skip empty split {split}")
            continue
        z = np.stack([sums[b] / max(counts[b], 1e-9) for b in ids]).astype(np.float32)
        z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
        zm = np.stack([msums[b] / max(mcounts[b], 1e-9) for b in ids]).astype(np.float32)
        zm = zm / np.maximum(np.linalg.norm(zm, axis=1, keepdims=True), 1e-9)
        meta = man.groupby("beatmap_id").agg(
            n_segments=("segment_idx", "nunique"),
            n_tokens=("n_tokens", "sum"))
        payload = {
            "ids": np.asarray(ids, np.int64),
            "z": z,          # judgement-weighted chart vector
            "zmean": zm,    # valid-token-mean chart vector
            "mass": np.asarray([counts[b] for b in ids], np.float32),
            "ntok": np.asarray([mcounts[b] for b in ids], np.float32),
            "n_segments": np.asarray([int(meta.loc[b, "n_segments"]) for b in ids], np.int16),
            "manifest_tokens": np.asarray([int(meta.loc[b, "n_tokens"]) for b in ids], np.int32),
        }
        if gsums:
            zg = np.stack([gsums.get(b, np.zeros_like(z[0])) / max(gcounts.get(b, 1e-9), 1e-9)
                           for b in ids]).astype(np.float32)
            zg = zg / np.maximum(np.linalg.norm(zg, axis=1, keepdims=True), 1e-9)
            payload["zg"] = zg
        np.savez_compressed(out / f"emb_{split}.npz", **payload)
        log(f"wrote {split}: charts={len(ids)} dim={z.shape[1]} zg={'yes' if gsums else 'no'}")
    (out / "manifest.json").write_text(json.dumps({
        "ckpt": str(args.ckpt), "arm": arm, "step": ck.get("step"),
        "window": int(model.window), "upper_window": int(model.upper_window),
        "segments": len(man), "charts": int(man.beatmap_id.nunique()),
        "splits": sorted(want), "elapsed_s": time.time() - t0,
    }, indent=2) + "\n")
    log(f"DONE elapsed={time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
