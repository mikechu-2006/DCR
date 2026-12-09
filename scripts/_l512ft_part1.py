#!/usr/bin/env python
"""L512 whole-chart BT fine-tune: Head-only vs Top-4 FT.

Plan: docs/plans/2026-12-08_l512_b_finetune.md

Both arms share the online encoder path (BF16 student forward, FP32 pooling and
readout), the same per-step bucketing / micro-batch partition, the same pairs and
the same starting B head.  Head-only freezes the encoder; Top-4 FT unfreezes
blocks 5-8 and the output LayerNorm and uses the two-pass score-gradient replay.

Stages
  check     asset hashes, archived-score reproduction, online vs cached z, val NLL
  align     step-0 arm parity, FP32/BF16 gradient alignment, frozen-param and
            global-token gradient checks
  profile   peak memory and stable step time for token buckets and the longest
            multi-segment chart
  train     both arms, milestones 0/50/100/200 (optionally 500/1000), val eval,
            drift diagnostics, checkpoints
  decide    apply the pre-registered continuation rules to val NLL
  eval      score val/test for one milestone and one arm
  finalize  locked-endpoint test readout + paired bootstrap + val-best readout
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "scripts"), str(REPO / "data2vec_main")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.charts import ChartStore  # noqa: E402
from d2v_main.config import load_config  # noqa: E402
from dcr.full_chart_data import build_roll, judgement_mass  # noqa: E402
from dcr.full_chart_encoder import FullChartModel, _block_mask  # noqa: E402
from step2_chart_encoder import ChartCache  # noqa: E402
from fit_core_readout import fit_beta, metrics, pair_arrays  # noqa: E402
from fit_radius_readout_matrix import ResidualArm  # noqa: E402

DEFAULTS = dict(
    ckpt=str(REPO / "results/s512l_attention_radius_20261205/pretrain/l512/s0/checkpoints/epoch07.pt"),
    emb_dir=str(REPO / "results/e3_e4/emb/l512/ep08"),
    head_dir=str(REPO / "results/e3_e4/headvar/tenseed_sched10_l512ep08/l512/ep08"),
    split_table=str(REPO / "data/processed/step1_h4c_fixed180_a995_split.parquet"),
    manifest=str(REPO / "data/processed/full_chart_segments.parquet"),
    osu_dir=str(REPO / "data/osu_cache"),
    config=str(REPO / "data2vec_main/configs/audio_style_a20.yaml"),
    out=str(REPO / "results/l512_b_finetune_20261208/s00"),
)
CKPT_SHA = "2045dd269c96038783cc77e01cae1fda24088cce97bd15aaa6e9dbbf80aa5cbd"
SPLIT_SHA = "8b5f7816b930b4ca976c8552f62ae463544a84a9de4c2543a17517d50d18a710"
MANIFEST_SHA = "f1db4eb09d9c4d359b77fddbf376baf5bd711ed5004972d99dc3b48ded6b8602"

ARM_S512L = dict(dim=512, layers=8, heads=8, ff_mult=4, conv_hidden=256,
                 local_layers=4, window=128, upper_window=512,
                 global_tokens=32, global_feedback=False, max_frames=23000)


def log(msg: str) -> None:
    print(f"[l512ft] {msg}", flush=True)


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2) + "\n")


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------- segments
class Segments:
    def __init__(self, manifest: Path):
        man = pd.read_parquet(manifest)
        self.segs: Dict[str, Dict[int, List[Tuple[int, int, int]]]] = {}
        self.ids: Dict[str, List[int]] = {}
        self.index: Dict[str, Dict[int, int]] = {}
        self.tokens: Dict[str, Dict[int, int]] = {}
        for split in ("train", "val", "test"):
            sub = man[man.split == split]
            d: Dict[int, List[Tuple[int, int, int]]] = {}
            for bid, g in sub.groupby("beatmap_id", sort=False):
                d[int(bid)] = [(int(r.start_frame), int(r.end_frame), int(r.n_tokens))
                               for r in g.itertuples()]
            self.segs[split] = d
            self.ids[split] = sorted(d)
            self.index[split] = {b: i for i, b in enumerate(self.ids[split])}
            self.tokens[split] = {b: sum(s[2] for s in v) for b, v in d.items()}


_W: dict = {}


def _worker_init(config_path: str, osu_dir: str, manifest: str, frame_hz: int,
                 sigma_ms: float, n_channels: int, max_entries: int) -> None:
    cfg = load_config(config_path)
    spec = ChannelSpec.from_config(cfg)
    man = pd.read_parquet(manifest)
    segs: Dict[int, List[Tuple[int, int]]] = {}
    for bid, g in man.groupby("beatmap_id", sort=False):
        segs[int(bid)] = [(int(r.start_frame), int(r.end_frame)) for r in g.itertuples()]
    store = ChartStore(osu_dir, ids=sorted(segs))
    cache = ChartCache(store, frame_hz, 800, sigma_ms, 100, spec=spec, max_entries=max_entries)
    _W.update(cache=cache, segs=segs)


def _load_chart(bid: int):
    cache = _W["cache"]
    segs = _W["segs"].get(int(bid))
    if segs is None:
        return int(bid), []
    events, _ = cache.get(int(bid))
    out = []
    for start, end in segs:
        x = build_roll(cache, int(bid), start, end)
        if x is None:
            continue
        nt = (x.shape[1] + 1) // 2
        p = judgement_mass(events, nt, start_frame=start, end_frame=end)
        out.append((x, p))
    return int(bid), out


class Loader:
    def __init__(self, args, workers: int):
        self.workers = max(0, int(workers))
        self.pool = None
        if self.workers > 0:
            self.pool = ProcessPoolExecutor(
                max_workers=self.workers, initializer=_worker_init,
                initargs=(args.config, args.osu_dir, args.manifest, 100, args.sigma_ms,
                          args.n_channels, args.worker_cache))

    def load(self, bids: Sequence[int]) -> List[Tuple[int, list]]:
        bids = [int(b) for b in bids]
        if self.pool is None:
            if not _W:
                _worker_init(args_dummy[0], args_dummy[1], args_dummy[2], 100, args_dummy[3],
                             args_dummy[4], 64)
            return [_load_chart(b) for b in bids]
        return list(self.pool.map(_load_chart, bids))

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)


args_dummy = [DEFAULTS["config"], DEFAULTS["osu_dir"], DEFAULTS["manifest"], 10.0, 20]


# ------------------------------------------------------------------------ model
def build_model(ckpt_path: Path, n_channels: int, device) -> FullChartModel:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck.get("args", {}) or {}
    kw = dict(ARM_S512L)
    kw["in_channels"] = int(n_channels)
    kw["dropout"] = float(a.get("dropout", 0.1))
    kw["upper_window"] = int(a.get("upper_window", 512) or 512)
    model = FullChartModel(**kw)
    model.load_state_dict(ck["model"], strict=True)
    # teacher / masked-LM head are not used by the supervised readout
    model.teacher_blocks = nn.ModuleList()
    model.teacher_norm = nn.Identity()
    model.teacher_globals = None
    model.student_head = nn.Identity()
    model.eval()
    return model.to(device)


def load_head(head_dir: Path, device) -> ResidualArm:
    ck = torch.load(head_dir / "B/s00/head.pt", map_location="cpu", weights_only=False)
    head = ResidualArm(512, 128, use_h=False, use_f=True)
    head.load_state_dict(ck["state_dict"], strict=True)
    return head.to(device).eval()


def load_stats(head_dir: Path, device):
    st = np.load(head_dir / "feature_stats.npz")
    w = np.load(head_dir / "A/w_A.npy").astype(np.float32)
    mu = st["mu"].astype(np.float32)
    sd = st["sd"].astype(np.float32)
    return (torch.from_numpy(w).to(device), torch.from_numpy(mu).to(device),
            torch.from_numpy(sd).to(device), st)


class Graph:
    def __init__(self, enc: FullChartModel, head: ResidualArm, w, mu, sd, device, amp: bool = True):
        self.enc = enc
        self.head = head
        self.w = w
        self.mu = mu
        self.sd = sd
        self.device = device
        self.amp = bool(amp)

    def _pool(self, h, p, slot, n):
        s = (h.float() * p.unsqueeze(-1)).sum(1)
        ps = p.sum(1)
        z = torch.zeros(n, h.shape[-1], device=h.device, dtype=torch.float32)
        z.index_add_(0, slot, s)
        psz = torch.zeros(n, device=h.device, dtype=torch.float32)
        psz.index_add_(0, slot, ps)
        return z / psz.clamp_min(1e-9).unsqueeze(-1)

    def readout(self, z):
        u = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        zh = (u - self.mu) / self.sd
        return (zh * self.w).sum(-1) + self.head(zh, zh)

    def forward_z(self, batch, grad: bool, ckpt: bool = False):
        X, P, v, slot, n = batch
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                if ckpt:
                    h = _student_forward_ckpt(self.enc, X, v)
                else:
                    h, _, _ = self.enc.forward_student(X, v, None)
            return self._pool(h, P, slot, n)

    def scores_nograd(self, batches) -> Tuple[np.ndarray, np.ndarray]:
        zs = [self.forward_z(b, grad=False).detach().cpu().numpy().astype(np.float32)
              for b in batches]
        z = np.concatenate(zs, 0) if len(zs) > 1 else zs[0]
        with torch.no_grad():
            s = self.readout(torch.from_numpy(z).to(self.device)).cpu().numpy().astype(np.float32)
        return z, s

    def backward_surrogate(self, batches, a: np.ndarray, ckpt_tokens: int) -> None:
        at = torch.from_numpy(a).to(self.device)
        off = 0
        for b in batches:
            n = b[4]
            big = int(b[2].sum().item()) > ckpt_tokens
            z = self.forward_z(b, grad=True, ckpt=big)
            s = self.readout(z)
            (at[off:off + n] * s).sum().backward()
            off += n


def _student_forward_ckpt(model: FullChartModel, x, valid):
    """Mirror of FullChartModel._run (sparse student) with upper-block checkpointing."""
    f = model._features(x)
    bsz, total, _ = f.shape
    local_bm = _block_mask("local", bsz, model.heads, total, valid, f.device, window=model.window)
    upper_bm = None
    if model.global_tokens > 0:
        upper_bm = _block_mask("local", bsz, model.heads, total + model.global_tokens, valid,
                               f.device, window=model.upper_window, gstart=total,
                               n_global=model.global_tokens, feedback=model.global_feedback)
    for i, blk in enumerate(model.blocks):
        if i == model.local_layers and model.global_tokens > 0:
            g = model.student_globals.expand(bsz, -1, -1)
            f = torch.cat([f, g], dim=1)
        bm = local_bm if i < model.local_layers else upper_bm
        if i < model.local_layers:
            with torch.no_grad():
                f = blk(f, bm)
        else:
            f = cp.checkpoint(lambda t, _b=blk, _m=bm: _b(t, _m), f, use_reentrant=False)
    out = model.norm(f)
    return out[:, :total]


# ------------------------------------------------------------------- batch build
def pack(charts: List[Tuple[int, list]], cap_tokens: int, cap_rows: int = 64) -> List[List[int]]:
    order = sorted(range(len(charts)), key=lambda i: (-sum(p.size for _, p in charts[i][1]), i))
    micros: List[List[int]] = []
    cur: List[int] = []
    cur_tok = 0
    for i in order:
        t = sum(p.size for _, p in charts[i][1])
        if cur and (cur_tok + t > cap_tokens or len(cur) >= cap_rows):
            micros.append(cur)
            cur, cur_tok = [], 0
        cur.append(i)
        cur_tok += t
    if cur:
        micros.append(cur)
    return micros


def build_batches(charts, micros, device, n_channels: int):
    batches = []
    for micro in micros:
        rows = []
        for slot, ci in enumerate(micro):
            for x, p in charts[ci][1]:
                rows.append((slot, x, p))
        Lmax = max(r[2].size for r in rows)
        fr = 2 * Lmax
        X = np.zeros((len(rows), n_channels, fr), dtype=np.float32)
        P = np.zeros((len(rows), Lmax), dtype=np.float32)
        v = np.zeros((len(rows),), dtype=np.int64)
        slot = np.zeros((len(rows),), dtype=np.int64)
        for k, (s, x, p) in enumerate(rows):
            X[k, :, :x.shape[1]] = x
            P[k, :p.size] = p
            v[k] = int(p.size)
            slot[k] = s
        batches.append((
            torch.from_numpy(X).to(device),
            torch.from_numpy(P).to(device),
            torch.from_numpy(v).to(device),
            torch.from_numpy(slot).to(device),
            len(micro),
        ))
    return batches


# --------------------------------------------------------------------- BT helpers
def bt_loss_np(s: np.ndarray, ia, ib, y, w):
    d = s[ib] - s[ia]
    nll = float((w * (np.logaddexp(0.0, d) - y * d)).sum() / w.sum())
    r = 1.0 / (1.0 + np.exp(-np.clip(d, -60, 60))) - y
    g = (w * r) / w.sum()
    a = np.zeros_like(s, dtype=np.float64)
    np.add.at(a, ib, g)
    np.add.at(a, ia, -g)
    return nll, a.astype(np.float32)


def bt_loss_torch(s, ia_t, ib_t, y_t, w_t):
    d = s[ib_t] - s[ia_t]
    return (w_t * (F.softplus(d) - y_t * d)).sum() / w_t.sum()


def l2(a, b) -> float:
    return float(np.linalg.norm(a - b))


# -------------------------------------------------------------------- evaluation
def score_bids(graph: Graph, segs: Segments, split: str, bids: Sequence[int], loader: Loader,
               cap: int, chunk: int, device, n_channels: int, need_u: bool = False):
    n = len(bids)
    z = np.zeros((n, 512), dtype=np.float32)
    s = np.zeros(n, dtype=np.float32)
    for c0 in range(0, n, chunk):
        part = list(bids[c0:c0 + chunk])
        loaded = loader.load(part)
        charts = [(b, segs.segs[split][b]) if False else (b, loaded[k][1]) for k, b in enumerate(part)]
        micros = pack(charts, cap)
        batches = build_batches(charts, micros, device, n_channels)
        zz, ss = graph.scores_nograd(batches)
        z[c0:c0 + len(part)] = zz
        s[c0:c0 + len(part)] = ss
    if need_u:
        u = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
        return z, s, u
    return z, s


def val_pairs_for(split_df: pd.DataFrame, split: str, index: Dict[int, int]):
    df = split_df[split_df.split == split]
    return pair_arrays(df, index, 0, 0)


def eval_arm(graph: Graph, segs: Segments, split_df, split: str, loader: Loader, cap: int,
             chunk: int, device, n_channels: int, out_dir: Path, pairs=None):
    ids = segs.ids[split]
    z, s, u = score_bids(graph, segs, split, ids, loader, cap, chunk, device, n_channels,
                         need_u=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"beatmap_id": np.asarray(ids, np.int64), "x": s.astype(np.float64)}).to_parquet(
        out_dir / f"scores_{split}.parquet", index=False)
    np.savez_compressed(out_dir / f"z_{split}.npz", ids=np.asarray(ids, np.int64),
                        z=z, u=u)
    if pairs is None:
        pairs = val_pairs_for(split_df, split, segs.index[split])
    return z, s, u, pairs


# ------------------------------------------------------------------------ drift
def drift_report(u0: np.ndarray, ut: np.ndarray, sd0: np.ndarray) -> dict:
    mu0 = u0.mean(0)
    mut = ut.mean(0)
    sd_t = ut.std(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = float(np.sqrt(np.mean(((mut - mu0) / sd0) ** 2)))
        ratio = np.abs(np.log(np.maximum(sd_t, 1e-12) / np.maximum(sd0, 1e-12)))
    cos = (u0 * ut).sum(1) / np.maximum(
        np.linalg.norm(u0, axis=1) * np.linalg.norm(ut, axis=1), 1e-12)
    return {
        "n": int(u0.shape[0]),
        "rms_std_mean_shift": shift,
        "log_sd_ratio_median": float(np.median(ratio)),
        "log_sd_ratio_p90": float(np.percentile(ratio, 90)),
        "cos_median": float(np.median(cos)),
        "cos_p5": float(np.percentile(cos, 5)),
        "cos_min": float(cos.min()),
    }


def param_rel_change(now: dict, ref: dict, prefix: str) -> float:
    num = 0.0
    den = 0.0
    for k, v in now.items():
        if k.startswith(prefix):
            num += float(((v - ref[k]) ** 2).sum())
            den += float((ref[k] ** 2).sum())
    return math.sqrt(num) / max(math.sqrt(den), 1e-12)
