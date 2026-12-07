#!/usr/bin/env python3
"""Extract frozen full-chart embeddings AND the 32 global tokens (E4).

One forward pass over every manifest segment produces, per split:

  emb_{split}.npz       z (judgement-weighted), zmean (valid-token mean), zg
                        (mean of the 32 global tokens) -- byte-identical protocol
                        to extract_full_chart_embed.py so the frozen readout
                        matrix can be refit on this host;
  globals_{split}.npz    G  float16 [n_charts, 32, dim]  per-chart global token
                        vectors (multi-segment charts: mean over segments, then
                        each token row L2-normalised), plus mass / ntok /
                        n_segments.

The global-token view is the E4 input: BD3/BD3z collapse the 32 vectors to a
single mean, which this cache lets us test against learnable aggregations.

Usage:
  python scripts/extract_full_chart_e4.py --ckpt .../epoch07.pt \
      --out-dir results/e3_e4/emb --globals-dir results/e3_e4/globals \
      --batch-size 4 --num-workers 4 --device cuda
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.config import load_config  # noqa: E402
from dcr.full_chart_encoder import FullChartModel  # noqa: E402
from extract_full_chart_embed import ARMS, EmbDataset, collate  # noqa: E402


def log(msg):
    print(f"[fc-e4] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--upper-window", type=int, default=None)
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--config", type=Path,
                    default=ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="emb_{split}.npz output directory")
    ap.add_argument("--globals-dir", type=Path, required=True,
                    help="globals_{split}.npz output directory")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--splits", default="train,val,test")
    args = ap.parse_args()

    out = args.out_dir
    gout = args.globals_dir
    out.mkdir(parents=True, exist_ok=True)
    gout.mkdir(parents=True, exist_ok=True)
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
    dim = int(pm["dim"])
    n_glob = int(pm["global_tokens"])
    log(f"ckpt={args.ckpt} arm={arm} step={ck.get('step')} mode={model.mode} "
        f"window={model.window} upper_window={model.upper_window} dim={dim} "
        f"globals={n_glob} device={args.device}")
    if n_glob <= 0:
        raise SystemExit("checkpoint has no global tokens; E4 needs a sparse arm")

    man = pd.read_parquet(args.manifest)
    want = set(x.strip() for x in args.splits.split(",") if x.strip())
    man = man[man.split.isin(want)].copy()
    if args.limit_charts:
        keep = set(sorted(man.beatmap_id.unique())[: args.limit_charts])
        man = man[man.beatmap_id.isin(keep)]
    log(f"segments={len(man)} charts={man.beatmap_id.nunique()} "
        f"splits={man.split.value_counts().to_dict()}")

    ds = EmbDataset(man, spec, frame_hz, sigma_ms)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True,
                        collate_fn=collate, drop_last=False)
    sums, counts, msums, mcounts = {}, {}, {}, {}
    gsums, gcounts = {}, {}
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
            wsum = (h * p.unsqueeze(-1)).sum(dim=1)
            psum = p.sum(dim=1).clamp_min(1e-9)
            msum = (h * v.unsqueeze(-1)).sum(dim=1)
            mcnt = valid.float()
            gv = g.float() if g is not None else None
        for j, bid in enumerate(batch["bid"]):
            bid = int(bid)
            sums[bid] = sums.get(bid, 0.0) + wsum[j].cpu().numpy()
            counts[bid] = counts.get(bid, 0.0) + float(psum[j])
            msums[bid] = msums.get(bid, 0.0) + msum[j].cpu().numpy()
            mcounts[bid] = mcounts.get(bid, 0.0) + float(mcnt[j])
            if gv is not None:
                a = gv[j].cpu().numpy()  # [32, dim]
                if bid in gsums:
                    gsums[bid] += a
                else:
                    gsums[bid] = a
                gcounts[bid] = gcounts.get(bid, 0.0) + 1.0
        seen += len(batch["bid"])
        if (bi + 1) % 200 == 0:
            el = time.time() - t0
            log(f"batch={bi+1}/{len(loader)} segs={seen} {seen/max(el,1e-9):.1f}/s "
                f"eta={el*(len(loader)-bi-1)/(bi+1):.0f}s")
    meta = man.groupby("beatmap_id").agg(
        n_segments=("segment_idx", "nunique"), n_tokens=("n_tokens", "sum"))
    for split in sorted(want):
        ids = sorted(int(b) for b in man.loc[man.split == split, "beatmap_id"].unique())
        if not ids:
            log(f"skip empty split {split}")
            continue
        z = np.stack([sums[b] / max(counts[b], 1e-9) for b in ids]).astype(np.float32)
        z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
        zm = np.stack([msums[b] / max(mcounts[b], 1e-9) for b in ids]).astype(np.float32)
        zm = zm / np.maximum(np.linalg.norm(zm, axis=1, keepdims=True), 1e-9)
        zg = np.stack([gsums[b].mean(axis=0) / max(gcounts[b], 1e-9) for b in ids]).astype(np.float32)
        zg = zg / np.maximum(np.linalg.norm(zg, axis=1, keepdims=True), 1e-9)
        payload = {
            "ids": np.asarray(ids, np.int64),
            "z": z, "zmean": zm, "zg": zg,
            "mass": np.asarray([counts[b] for b in ids], np.float32),
            "ntok": np.asarray([mcounts[b] for b in ids], np.float32),
            "n_segments": np.asarray([int(meta.loc[b, "n_segments"]) for b in ids], np.int16),
            "manifest_tokens": np.asarray([int(meta.loc[b, "n_tokens"]) for b in ids], np.int32),
        }
        np.savez_compressed(out / f"emb_{split}.npz", **payload)
        G = np.stack([gsums[b] / max(gcounts[b], 1e-9) for b in ids]).astype(np.float32)
        G = G / np.maximum(np.linalg.norm(G, axis=2, keepdims=True), 1e-9)
        np.savez_compressed(
            gout / f"globals_{split}.npz",
            ids=np.asarray(ids, np.int64),
            G=G.astype(np.float16),
            mass=np.asarray([counts[b] for b in ids], np.float32),
            ntok=np.asarray([mcounts[b] for b in ids], np.float32),
            n_segments=np.asarray([int(meta.loc[b, "n_segments"]) for b in ids], np.int16),
        )
        log(f"wrote {split}: charts={len(ids)} dim={z.shape[1]} G={G.shape}")

    common = {
        "ckpt": str(args.ckpt), "arm": arm, "step": ck.get("step"),
        "window": int(model.window), "upper_window": int(model.upper_window),
        "segments": len(man), "charts": int(man.beatmap_id.nunique()),
        "splits": sorted(want), "elapsed_s": round(time.time() - t0, 1),
        "device": str(args.device), "torch": torch.__version__,
    }
    (out / "manifest.json").write_text(json.dumps(common, indent=2) + "\n")
    (gout / "manifest.json").write_text(json.dumps(common, indent=2) + "\n")
    log(f"DONE elapsed={time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
