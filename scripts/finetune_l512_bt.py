#!/usr/bin/env python
"""L512 whole-chart BT fine-tune: Head-only vs Top-4 FT.

Plan: docs/plans/2026-12-08_l512_b_finetune.md

Both arms share the online encoder path (BF16 student forward, FP32 pooling and
readout), the same per-step bucketing / micro-batch partition, the same pairs and
the same starting B head.  Head-only freezes the encoder; Top-4 FT unfreezes
blocks 5-8 and the output LayerNorm and uses the two-pass score-gradient replay.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
from torch.nn.attention.flex_attention import create_block_mask  # noqa: E402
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
MILESTONES = (0, 50, 100, 200, 500, 1000)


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
        self.init_args = (args.config, args.osu_dir, args.manifest, 100,
                          args.sigma_ms, args.n_channels, args.worker_cache)
        self.pool = None
        if int(workers) > 0:
            self.pool = ProcessPoolExecutor(max_workers=int(workers),
                                            initializer=_worker_init,
                                            initargs=self.init_args)

    def load(self, bids: Sequence[int]) -> List[Tuple[int, list]]:
        bids = [int(b) for b in bids]
        if self.pool is None:
            if not _W:
                _worker_init(*self.init_args)
            return [_load_chart(b) for b in bids]
        return list(self.pool.map(_load_chart, bids))

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)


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


def load_head_ensemble(head_dir: Path, k: int, device):
    heads = []
    for i in range(int(k)):
        ck = torch.load(head_dir / f"B/s{i:02d}/head.pt", map_location="cpu", weights_only=False)
        h = ResidualArm(512, 128, use_h=False, use_f=True)
        h.load_state_dict(ck["state_dict"], strict=True)
        h.to(device).eval()
        for p in h.parameters():
            p.requires_grad_(False)
        heads.append(h)
    return heads


def load_stats(head_dir: Path, device):
    st = np.load(head_dir / "feature_stats.npz")
    w = np.load(head_dir / "A/w_A.npy").astype(np.float32)
    mu = st["mu"].astype(np.float32)
    sd = st["sd"].astype(np.float32)
    sd = np.where(sd > 1e-9, sd, 1.0).astype(np.float32)
    return (torch.from_numpy(w).to(device), torch.from_numpy(mu).to(device),
            torch.from_numpy(sd).to(device), st)


class Graph:
    def __init__(self, enc, head, w, mu, sd, device, amp=True, heads=None):
        self.enc = enc
        self.head = head
        self.heads = list(heads) if heads is not None else None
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
        base = (zh * self.w).sum(-1)
        if self.heads is not None:
            f = 0.0
            for h in self.heads:
                f = f + h(zh, zh)
            return base + f / len(self.heads)
        return base + self.head(zh, zh)

    def forward_z(self, batch, grad: bool, ckpt: bool = False):
        X, P, v, slot, n = batch
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                h = forward_student_t(self.enc, X, v, ckpt=ckpt)
            return self._pool(h, P, slot, n)

    def z_all_nograd(self, batches):
        zs = [self.forward_z(b, grad=False).detach().cpu().numpy().astype(np.float32)
              for b in batches]
        return np.concatenate(zs, 0) if len(zs) > 1 else zs[0]

    def scores_nograd(self, batches):
        z = self.z_all_nograd(batches)
        with torch.no_grad():
            s = self.readout(torch.from_numpy(z).to(self.device)).cpu().numpy().astype(np.float32)
        return z, s

    def scores_nograd_ordered(self, batches, order):
        z, s = self.scores_nograd(batches)
        n = len(order)
        zo = np.empty((n, z.shape[1]), dtype=np.float32)
        zo[order] = z
        so = np.empty(n, dtype=np.float32)
        so[order] = s
        return zo, so

    def scores_from_z(self, z_np):
        zt = torch.from_numpy(z_np).to(self.device)
        return self.readout(zt)

    def readout_np(self, z_np, head=None) -> np.ndarray:
        zt = torch.from_numpy(z_np).to(self.device)
        u = zt / zt.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        zh = (u - self.mu) / self.sd
        with torch.no_grad():
            s = (zh * self.w).sum(-1) + (head or self.head)(zh, zh)
        return s.cpu().numpy().astype(np.float32)

    def backward_surrogate(self, batches, a: np.ndarray, ckpt_tokens: int):
        at = torch.from_numpy(a).to(self.device)
        off = 0
        for b in batches:
            n = b[4]
            big = int(b[2].sum().item()) > int(ckpt_tokens)
            z = self.forward_z(b, grad=True, ckpt=big)
            s = self.readout(z)
            (at[off:off + n] * s).sum().backward()
            off += n


_CBM_T = None


def _mask_dynamic(kind, bsz, heads, total, valid_len, window, gstart, n_global, feedback):
    """BlockMask whose integer parameters are tensors.

    The model builds its masks with python scalars (window, gstart), so
    torch.compile guards on every distinct sequence length and recompiles per
    micro-batch.  Capturing the scalars as 0-dim tensors keeps one compiled
    graph per (kind, feedback) and is numerically identical.
    """
    global _CBM_T
    dev = valid_len.device
    w_t = torch.as_tensor(int(window), device=dev)
    n_t = torch.as_tensor(int(n_global), device=dev)
    g_t = None if gstart is None else torch.as_tensor(int(gstart), device=dev)
    fb = bool(feedback)

    def mod(b, h, q, k):
        n = valid_len[b]
        cq = q < n
        ck = k < n
        if kind == "full":
            return cq & ck
        out = cq & ck & ((q - k).abs() <= w_t)
        if g_t is not None:
            gq = (q >= g_t) & (q < g_t + n_t)
            gk = (k >= g_t) & (k < g_t + n_t)
            if fb:
                out = out | (cq & gk)
            out = out | (gq & ck) | (gq & gk)
        return out

    if _CBM_T is None:
        _CBM_T = torch.compile(create_block_mask, dynamic=True)
    # Build masks under a fixed grad mode: torch.compile guards on grad mode, and
    # the no_grad variant falls back to materialising a dense (B,H,Q,KV) mask.
    with torch.enable_grad():
        return _CBM_T(mod, bsz, heads, total, total, dev, 128)


def forward_student_t(model, x, valid, ckpt: bool = False):
    """Student forward mirroring FullChartModel._run, with dynamic masks and
    optional upper-block checkpointing."""
    f = model._features(x)
    bsz, total, _ = f.shape
    local_bm = _mask_dynamic("local", bsz, model.heads, total, valid,
                             model.window, None, 0, True)
    upper_bm = None
    if model.global_tokens > 0:
        upper_bm = _mask_dynamic("local", bsz, model.heads, total + model.global_tokens,
                                 valid, model.upper_window, total, model.global_tokens,
                                 model.global_feedback)
    for i, blk in enumerate(model.blocks):
        if i == model.local_layers and model.global_tokens > 0:
            g = model.student_globals.expand(bsz, -1, -1)
            f = torch.cat([f, g], dim=1)
        bm = local_bm if i < model.local_layers else upper_bm
        if ckpt and i >= model.local_layers:
            f = cp.checkpoint(lambda t, _b=blk, _m=bm: _b(t, _m), f, use_reentrant=False)
        else:
            f = blk(f, bm)
    return model.norm(f)[:, :total]


def _student_forward_ckpt(model, x, valid):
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
def pack(charts, cap_tokens: int, cap_rows: int = 64):
    order = sorted(range(len(charts)),
                   key=lambda i: (-sum(p.size for _, p in charts[i][1]), i))
    micros, cur, cur_tok = [], [], 0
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
        batches.append((torch.from_numpy(X).to(device),
                        torch.from_numpy(P).to(device),
                        torch.from_numpy(v).to(device),
                        torch.from_numpy(slot).to(device),
                        len(micro)))
    return batches


# --------------------------------------------------------------------- BT helpers
def bt_loss_np(s, ia, ib, y, w):
    d = s[ib] - s[ia]
    nll = float((w * (np.logaddexp(0.0, d) - y * d)).sum() / w.sum())
    r = 1.0 / (1.0 + np.exp(-np.clip(d, -60, 60))) - y
    g = (w * r) / w.sum()
    a = np.zeros(s.shape[0], dtype=np.float64)
    np.add.at(a, ib, g)
    np.add.at(a, ia, -g)
    return nll, a.astype(np.float32)


def bt_loss_torch(s, ia_t, ib_t, y_t, w_t):
    d = s[ib_t] - s[ia_t]
    return (w_t * (F.softplus(d) - y_t * d)).sum() / w_t.sum()


# -------------------------------------------------------------------- evaluation
def score_bids(graph, split: str, bids, loader, cap, chunk, device, n_channels, segs):
    n = len(bids)
    z = np.zeros((n, 512), dtype=np.float32)
    s = np.zeros(n, dtype=np.float32)
    for c0 in range(0, n, chunk):
        part = list(bids[c0:c0 + chunk])
        charts = loader.load(part)
        empty = [int(b) for b, s in charts if not s]
        if empty:
            raise SystemExit(f"score_bids: charts failed to load: {empty[:10]}")
        micros = pack(charts, cap)
        batches = build_batches(charts, micros, device, n_channels)
        zz, ss = graph.scores_nograd(batches)
        order = [ci for micro in micros for ci in micro]
        zo = np.empty_like(zz)
        so = np.empty_like(ss)
        zo[order] = zz
        so[order] = ss
        z[c0:c0 + len(part)] = zo
        s[c0:c0 + len(part)] = so
        del batches
    u = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    return z, s, u


def drift_report(u0, ut, sd0):
    mu0, mut = u0.mean(0), ut.mean(0)
    sd_t = ut.std(0)
    shift = float(np.sqrt(np.mean(((mut - mu0) / np.maximum(sd0, 1e-12)) ** 2)))
    ratio = np.abs(np.log(np.maximum(sd_t, 1e-12) / np.maximum(sd0, 1e-12)))
    cos = (u0 * ut).sum(1) / np.maximum(
        np.linalg.norm(u0, axis=1) * np.linalg.norm(ut, axis=1), 1e-12)
    return {"n": int(u0.shape[0]),
            "rms_std_mean_shift": shift,
            "mean_shift_rms": float(np.sqrt(np.mean((mut - mu0) ** 2))),
            "log_sd_ratio_median": float(np.median(ratio)),
            "log_sd_ratio_p90": float(np.percentile(ratio, 90)),
            "cos_median": float(np.median(cos)),
            "cos_p5": float(np.percentile(cos, 5)),
            "cos_min": float(cos.min())}


def rel_change(now, ref, names):
    num = den = 0.0
    for k in names:
        if k not in now or ref is None or k not in ref:
            continue
        num += float(((now[k] - ref[k]) ** 2).sum())
        den += float((ref[k] ** 2).sum())
    return math.sqrt(num) / max(math.sqrt(den), 1e-12)


def cluster_labels(tab: pd.DataFrame, pp):
    groups = [g for _, g in tab.groupby("player_id", sort=False)]
    base = [int(g["player_id_base"].iloc[0]) for g in groups]
    uniq = {b: i for i, b in enumerate(sorted(set(base)))}
    mapped = np.asarray([uniq[b] for b in base], np.int64)
    return mapped[pp], len(uniq)



# ----------------------------------------------------------------------- trainer
def opt_state_cpu(opt):
    sd = opt.state_dict()
    st = {}
    for k, v in sd["state"].items():
        st[k] = {kk: (vv.detach().cpu() if torch.is_tensor(vv) else vv) for kk, vv in v.items()}
    return {"state": st, "param_groups": sd["param_groups"]}


class Trainer:
    def __init__(self, args, with_pairs: bool = True):
        self.args = args
        self.head_mode = str(getattr(args, "head_mode", "train_single"))
        self.objective = str(getattr(args, "objective", "bt"))
        self.skip_head_only = bool(getattr(args, "skip_head_only", False))
        self.out = Path(args.out)
        self.device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        torch.manual_seed(int(args.seed))
        np.random.seed(int(args.seed))
        self.segs = Segments(Path(args.manifest))
        self.split_df = pd.read_parquet(args.split_table)
        self.nch = int(args.n_channels)
        self.loader = Loader(args, args.workers)
        w, mu, sd, st = load_stats(Path(args.head_dir), self.device)
        self.w, self.mu, self.sd = w, mu, sd
        self.sd_np = sd.detach().cpu().numpy()
        self.enc_h = build_model(Path(args.ckpt), self.nch, self.device)
        self.enc_f = copy.deepcopy(self.enc_h)
        self.head_h = load_head(Path(args.head_dir), self.device)
        self.head_f = load_head(Path(args.head_dir), self.device)
        self.head_ref = copy.deepcopy(self.head_f).eval()
        for p in self.head_ref.parameters():
            p.requires_grad_(False)
        # frozen archived heads for the official 10-head ensemble readout
        self.heads_eval = load_head_ensemble(Path(args.head_dir),
                                             int(getattr(args, "ens_heads", 10)), self.device)
        self.heads_ens = None
        graph_f_head = self.head_f
        if self.head_mode == "frozen_ens10":
            self.heads_ens = self.heads_eval
            graph_f_head = None
        self.graph_h = Graph(self.enc_h, self.head_h, w, mu, sd, self.device)
        self.graph_f = Graph(self.enc_f, graph_f_head, w, mu, sd, self.device,
                             heads=self.heads_ens)
        self._freeze()
        self.ref = {k: v.detach().cpu().clone() for k, v in self.enc_f.state_dict().items()}
        self.block_params = [p for blk in self.enc_f.blocks[4:] for p in blk.parameters()]
        self.norm_params = list(self.enc_f.norm.parameters())
        groups = [dict(params=self.block_params, lr=float(args.enc_lr), weight_decay=1e-2),
                  dict(params=self.norm_params, lr=float(args.enc_lr), weight_decay=0.0)]
        bases = [float(args.enc_lr), float(args.enc_lr)]
        if self.head_mode == "train_single":
            groups.append(dict(params=list(self.head_f.parameters()),
                               lr=float(args.head_lr), weight_decay=1e-4))
            bases.append(float(args.head_lr))
        self._ft_bases = bases
        self.opt_f = torch.optim.AdamW(groups)
        self.opt_h = torch.optim.AdamW(list(self.head_h.parameters()),
                                       lr=float(args.head_lr), weight_decay=1e-4)
        self.step = 0
        self.tokens_seen = 0
        self.milestones = sorted(int(x) for x in str(args.milestones).split(",") if x.strip())
        self.base_monitor_u = None
        self.base_val_u = None
        self.pairs_train = self.pairs_val = self.pairs_test = None
        self.monitor = None
        self.T_train = None
        self.M_train = None
        if with_pairs:
            self.make_pairs()
            if self.objective in ("pointwise", "pair_soft"):
                self.make_targets()

    # ---------------------------------------------------------------- setup
    def _freeze(self):
        for p in self.enc_f.parameters():
            p.requires_grad_(False)
        for blk in self.enc_f.blocks[4:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in self.enc_f.norm.parameters():
            p.requires_grad_(True)
        for p in self.enc_h.parameters():
            p.requires_grad_(False)
        if self.head_mode != "train_single":
            for p in self.head_f.parameters():
                p.requires_grad_(False)

    def make_pairs(self):
        df = self.split_df
        self.pairs_train = pair_arrays(df[df.split == "train"], self.segs.index["train"],
                                       int(self.args.train_pairs), int(self.args.seed))
        self.pairs_val = pair_arrays(df[df.split == "val"], self.segs.index["val"], 0, 0)
        self.pairs_test = pair_arrays(df[df.split == "test"], self.segs.index["test"], 0, 0)
        rng = np.random.default_rng(np.random.SeedSequence([0, 20261208]))
        nm = min(int(self.args.monitor_pairs), len(self.pairs_train[2]))
        self.monitor_idx = np.sort(rng.choice(len(self.pairs_train[2]), size=nm, replace=False))
        ia, ib = self.pairs_train[0][self.monitor_idx], self.pairs_train[1][self.monitor_idx]
        y, w = self.pairs_train[2][self.monitor_idx], self.pairs_train[3][self.monitor_idx]
        gidx = np.unique(np.concatenate([ia, ib]))
        pos = {int(g): i for i, g in enumerate(gidx)}
        bids = np.asarray([int(self.segs.ids["train"][int(g)]) for g in gidx], np.int64)
        self.monitor = dict(ia=np.asarray([pos[int(g)] for g in ia], np.int32),
                            ib=np.asarray([pos[int(g)] for g in ib], np.int32),
                            y=y, w=w, bids=bids)
        log(f"pairs train={len(self.pairs_train[2])} val={len(self.pairs_val[2])} "
            f"test={len(self.pairs_test[2])} monitor={nm} monitor_charts={len(bids)}")

    # ------------------------------------------------------- pointwise targets
    def make_targets(self):
        args = self.args
        col = str(getattr(args, "target_col", "loss"))
        df = self.split_df[self.split_df.split == "train"].copy()
        if col not in df.columns:
            raise SystemExit(f"target column {col} missing from the split table")
        if "loss" not in df.columns or col != "loss":
            raise SystemExit("pointwise objective currently supports the loss column")
        g = df.groupby("player_id")[col]
        kind = str(getattr(args, "target_kind", "loss"))
        center = str(getattr(args, "center", "player"))
        if kind == "rank":
            # within-player rank of the record target, 0 = easiest .. 1 = hardest;
            # this is the aligned aggregate of the same information the pair signs
            # carry, so it isolates "dense but aligned" from O1's "dense but not".
            ranks = g.rank(method="average")
            n_p = g.transform("size").clip(lower=2)
            df["t"] = (ranks - 1.0) / (n_p - 1.0) - 0.5
            center = "rank"
        elif center == "player":
            df["t"] = df[col] - g.transform("mean")
        elif center == "player_sd":
            sd = g.transform("std").replace(0.0, np.nan).fillna(1.0)
            df["t"] = (df[col] - g.transform("mean")) / sd
        else:
            df["t"] = df[col]
        lam = float(getattr(args, "target_shrink", 5.0))
        agg = df.groupby("beatmap_id")["t"].agg(["sum", "size"])
        ids = self.segs.ids["train"]
        pos = self.segs.index["train"]
        T = np.full(len(ids), np.nan, np.float32)
        M = np.zeros(len(ids), np.float32)
        for bid, row in agg.iterrows():
            i = pos.get(int(bid))
            if i is None:
                continue
            n = float(row["size"])
            T[i] = float(row["sum"]) / (n + lam)
            M[i] = n / (n + lam)
        ok = np.isfinite(T)
        mu = float(T[ok].mean())
        sd = float(T[ok].std())
        sd = sd if sd > 1e-9 else 1.0
        T[ok] = (T[ok] - mu) / sd
        self.T_train, self.M_train = T, M
        self.target_stats = {"col": col, "center": center, "shrink": lam,
                             "n_charts": int(ok.sum()), "mu": mu, "sd": sd,
                             "m_mean": float(M[ok].mean())}
        log("targets: " + json.dumps(self.target_stats))

    # ------------------------------------------------------------- optimiser
    def warmup(self, opt, step: int):
        fac = min(1.0, float(step) / max(1.0, float(self.args.warmup)))
        for g, base in zip(opt.param_groups, self._base_lrs(opt)):
            g["lr"] = float(base) * fac

    def _base_lrs(self, opt):
        if opt is self.opt_f:
            return list(self._ft_bases)
        return [self.args.head_lr]

    def ft_params(self):
        ps = list(self.block_params) + list(self.norm_params)
        if self.head_mode == "train_single":
            ps += list(self.head_f.parameters())
        return ps

    def ens_score(self, z_np):
        zt = torch.from_numpy(np.ascontiguousarray(z_np, dtype=np.float32)).to(self.device)
        u = zt / zt.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        zh = (u - self.mu) / self.sd
        base = (zh * self.w).sum(-1)
        f = 0.0
        with torch.no_grad():
            for h in self.heads_eval:
                f = f + h(zh, zh)
        return (base + f / len(self.heads_eval)).cpu().numpy().astype(np.float64)

    def grad_norms(self):
        def n(ps):
            tot = 0.0
            for p in ps:
                if p.grad is not None:
                    tot += float(p.grad.detach().float().pow(2).sum())
            return math.sqrt(tot)
        head_ps = list(self.head_f.parameters()) if self.head_mode == "train_single" else []
        return n(self.block_params) + 0.0, n(self.norm_params), n(head_ps)

    # ---------------------------------------------------------------- step io
    def bids_of(self, gidx, split: str = "train"):
        ids = self.segs.ids[split]
        return [int(ids[int(g)]) for g in gidx]

    def step_data(self, step: int):
        ia_, ib_, y_, w_, _pp = self.pairs_train
        rng = np.random.default_rng(np.random.SeedSequence([int(self.args.pair_seed), int(step)]))
        idx = rng.integers(0, len(y_), size=int(self.args.batch_pairs))
        ia, ib, y, w = ia_[idx], ib_[idx], y_[idx], w_[idx]
        unique = np.unique(np.concatenate([ia, ib]))
        return ia, ib, y, w, unique

    # ------------------------------------------------------------- checkpoint
    def save_checkpoint(self, step: int):
        d = self.out / f"step_{step:06d}"
        (d / "head_only").mkdir(parents=True, exist_ok=True)
        (d / "top4_ft").mkdir(parents=True, exist_ok=True)
        torch.save({"head": {k: v.detach().cpu() for k, v in self.head_h.state_dict().items()},
                    "meta": {"step": step, "arm": "head_only",
                             "encoder": "frozen ep08 (same as step 0)"}},
                   d / "head_only" / "head.pt")
        head_state = ({k: v.detach().cpu() for k, v in self.head_f.state_dict().items()}
                      if self.head_f is not None else None)
        torch.save({"model": {k: v.detach().cpu() for k, v in self.enc_f.state_dict().items()},
                    "head": head_state,
                    "head_mode": self.head_mode,
                    "meta": {"step": step, "arm": "top4_ft", "enc_lr": self.args.enc_lr,
                             "head_lr": self.args.head_lr, "warmup": self.args.warmup,
                             "head_mode": self.head_mode}},
                   d / "top4_ft" / "encoder.pt")
        if step > 0:
            torch.save({"step": int(step), "tokens": int(self.tokens_seen),
                        "opt_f": opt_state_cpu(self.opt_f), "opt_h": opt_state_cpu(self.opt_h)},
                       d / "state.pt")

    def load_checkpoint(self, step: int):
        d = self.out / f"step_{step:06d}"
        ck = torch.load(d / "top4_ft" / "encoder.pt", map_location="cpu", weights_only=False)
        self.enc_f.load_state_dict(ck["model"], strict=True)
        if self.head_f is not None and ck.get("head") is not None:
            self.head_f.load_state_dict(ck["head"], strict=True)
        ck = torch.load(d / "head_only" / "head.pt", map_location="cpu", weights_only=False)
        self.head_h.load_state_dict(ck["head"], strict=True)
        st = torch.load(d / "state.pt", map_location="cpu", weights_only=False)
        try:
            self.opt_f.load_state_dict(st["opt_f"])
            self.opt_h.load_state_dict(st["opt_h"])
        except Exception as exc:  # evaluation-only loads do not need optimizer state
            log(f"warning: optimizer state not restored ({exc})")
        self.step = int(st["step"])
        self.tokens_seen = int(st.get("tokens", 0))
        self._load_drift_base()
        log(f"resumed from step {self.step} ({d})")

    # ---------------------------------------------------------------- drift
    def param_drift(self):
        sd = self.enc_f.state_dict()
        def rel(prefixes):
            num = torch.zeros((), device=self.device)
            den = torch.zeros((), device=self.device)
            for k, v in sd.items():
                if any(k.startswith(p) for p in prefixes):
                    r = self.ref[k].to(v.device)
                    num = num + (v.detach() - r).pow(2).sum()
                    den = den + r.pow(2).sum()
            return float((num / den.clamp_min(1e-24)).sqrt())
        return {"blocks_5_8": rel(("blocks.4.", "blocks.5.", "blocks.6.", "blocks.7.")),
                "norm": rel(("norm.",)),
                "conv_stem_frozen": rel(("conv.",))}

    # -------------------------------------------------------------- milestone
    def _load_drift_base(self):
        bp = self.out / "drift_base.npz"
        if bp.exists():
            b = np.load(bp)
            self.base_monitor_u = b["monitor_u"]
            self.base_val_u = b["val_u"]
        return self.base_val_u is not None

    def milestone(self, step: int):
        if step > 0 and (self.base_val_u is None or self.base_monitor_u is None):
            if not self._load_drift_base():
                raise SystemExit(f"step {step}: drift baseline missing")
        d = self.out / f"step_{step:06d}"
        self.save_checkpoint(step)
        res = {"step": int(step), "tokens": int(self.tokens_seen), "arms": {}, "monitor": {}}
        ia, ib, y, w, pp = self.pairs_val
        arms = [("top4_ft", self.graph_f)]
        if not self.skip_head_only:
            arms.insert(0, ("head_only", self.graph_h))
        for name, graph in arms:
            arm_dir = d / name
            arm_dir.mkdir(parents=True, exist_ok=True)
            z, s, u = score_bids(graph, "val", self.segs.ids["val"], self.loader,
                                 int(self.args.eval_mb_tokens), int(self.args.eval_chunk),
                                 self.device, self.nch, self.segs)
            x = s.astype(np.float64)
            pd.DataFrame({"beatmap_id": np.asarray(self.segs.ids["val"], np.int64),
                          "x": x}).to_parquet(arm_dir / "scores_val.parquet", index=False)
            np.savez_compressed(arm_dir / "zval.npz",
                                ids=np.asarray(self.segs.ids["val"], np.int64), z=z, u=u)
            beta, _ = fit_beta(x, ia, ib, y, w)
            m = metrics(x, ia, ib, y, w, pp, beta)
            write_json(arm_dir / "metrics_val.json", m)
            xe = self.ens_score(z)
            beta_e, _ = fit_beta(xe, ia, ib, y, w)
            me = metrics(xe, ia, ib, y, w, pp, beta_e)
            write_json(arm_dir / "metrics_val_ens.json", me)
            pd.DataFrame({"beatmap_id": np.asarray(self.segs.ids["val"], np.int64),
                          "x": xe}).to_parquet(arm_dir / "scores_val_ens.parquet", index=False)
            res.setdefault("arms_ens", {})[name] = me
            if step == 0 and not hasattr(self, "ens_base"):
                self.ens_base = float(me["record"])
            if name == "top4_ft":
                # frozen step-0 head on the adapted representation: separates a
                # representation gain from head co-adaptation
                xr = self.graph_f.readout_np(z, self.head_ref).astype(np.float64)
                beta_r, _ = fit_beta(xr, ia, ib, y, w)
                write_json(arm_dir / "metrics_val_frozenhead.json",
                           metrics(xr, ia, ib, y, w, pp, beta_r))
                res["frozenhead"] = metrics(xr, ia, ib, y, w, pp, beta_r)
            # monitor pairs (train) and drift
            mz, ms, mu_ = score_bids(graph, "train", self.monitor["bids"], self.loader,
                                     int(self.args.eval_mb_tokens), int(self.args.eval_chunk),
                                     self.device, self.nch, self.segs)
            mi, mj = self.monitor["ia"], self.monitor["ib"]
            dlt = ms[mj] - ms[mi]
            nll_m = float((self.monitor["w"] * (np.logaddexp(0.0, dlt) - self.monitor["y"] * dlt)).sum()
                          / self.monitor["w"].sum())
            if self.objective == "pointwise" and self.M_train is not None:
                pos_tr = self.segs.index["train"]
                tv = np.asarray([self.T_train[pos_tr[int(b)]] if int(b) in pos_tr else np.nan
                                 for b in self.monitor["bids"]], np.float64)
                okt = np.isfinite(tv)
                if int(okt.sum()) > 10:
                    rho_t = float(pd.Series(ms[okt]).corr(pd.Series(tv[okt]), method="spearman"))
                    res["target_spearman"] = rho_t
                    res.setdefault("monitor_spearman", {})[name] = rho_t
            drift = {"monitor": None, "val": None, "param": self.param_drift()}
            if step == 0:
                self.base_monitor_u = mu_.copy()
                self.base_val_u = u.copy()
                np.savez_compressed(self.out / "drift_base.npz",
                                    monitor_ids=self.monitor["bids"], monitor_u=mu_,
                                    val_ids=np.asarray(self.segs.ids["val"], np.int64), val_u=u)
                drift["monitor"] = {"n": int(mu_.shape[0]), "cos_median": 1.0, "cos_p5": 1.0}
                drift["val"] = {"n": int(u.shape[0]), "cos_median": 1.0, "cos_p5": 1.0}
            else:
                drift["monitor"] = drift_report(self.base_monitor_u, mu_, self.sd_np)
                drift["val"] = drift_report(self.base_val_u, u, self.sd_np)
            write_json(arm_dir / "drift.json", drift)
            res["arms"][name] = m
            res["monitor"][name] = {"nll": nll_m, "beta_free": True}
            log(f"step={step} {name}: val record={m['record']:.6f} "
                f"ens={me['record']:.6f} pair={m['pair']:.6f} beta={beta:.4f} "
                f"monitor_nll={nll_m:.6f} cos_med={drift['val']['cos_median']:.6f}")
            del z, s, u, mz, ms, mu_
        if "head_only" in res["arms"]:
            res["delta_val_record"] = (res["arms"]["top4_ft"]["record"]
                                       - res["arms"]["head_only"]["record"])
        else:
            res["delta_val_record"] = None
        fe = res["arms_ens"]["top4_ft"]["record"]
        res["delta_val_ens"] = float(fe - getattr(self, "ens_base", fe))
        write_json(d / "milestone.json", res)
        log(f"step={step} delta_val_record={res['delta_val_record']} "
            f"delta_val_ens={res['delta_val_ens']:+.6f}")
        return res

    # ------------------------------------------------------------------ train
    def run(self, target: int):
        if self.objective == "pointwise":
            return self.train_loop_pointwise(target)
        return self.train_loop(target)

    def train_loop_pointwise(self, target: int):
        args = self.args
        device = self.device
        if self.T_train is None:
            self.make_targets()
        T, M = self.T_train, self.M_train
        ok = np.isfinite(T)
        curve = open(self.out / "curve.jsonl", "a", encoding="utf-8")
        tp = ThreadPoolExecutor(max_workers=1)

        def sample(step):
            rng = np.random.default_rng(np.random.SeedSequence([int(args.pair_seed), 10000 + int(step)]))
            k = min(int(args.charts_per_step), int(ok.sum()))
            idx = np.sort(rng.choice(np.flatnonzero(ok), size=k, replace=False))
            return idx, [int(self.segs.ids["train"][i]) for i in idx]

        idx, bids = sample(self.step + 1)
        fut = tp.submit(self.loader.load, bids)
        skipped = 0
        for step in range(self.step + 1, target + 1):
            t0 = time.time()
            charts = fut.result()
            wait_s = time.time() - t0
            empty = [int(b) for b, s in charts if not s]
            if empty:
                raise SystemExit(f"pointwise step {step}: charts failed to load: {empty[:10]}")
            idx_n = bids_n = None
            if step + 1 <= target:
                idx_n, bids_n = sample(step + 1)
                fut = tp.submit(self.loader.load, bids_n)
            micros = pack(charts, int(args.mb_tokens))
            order = [ci for micro in micros for ci in micro]
            batches = build_batches(charts, micros, device, self.nch)
            T_pack = T[idx[order]].astype(np.float32)
            M_pack = M[idx[order]].astype(np.float32)
            t_t = torch.from_numpy(T_pack).to(device)
            m_t = torch.from_numpy(M_pack).to(device)
            n_tok = int(sum(int(b[2].sum().item()) for b in batches))
            torch.cuda.reset_peak_memory_stats()
            self.opt_f.zero_grad(set_to_none=True)
            denom = max(float(M_pack.sum()), 1e-9)
            off = 0
            loss_val = 0.0
            for b in batches:
                n = b[4]
                big = int(b[2].sum().item()) > int(args.ckpt_tokens)
                z = self.graph_f.forward_z(b, grad=True, ckpt=big)
                s = self.graph_f.readout(z)
                diff = s - t_t[off:off + n]
                lm = (m_t[off:off + n] * diff * diff).sum() / denom
                lm.backward()
                loss_val += float(lm.detach())
                off += n
            gn_enc, gn_norm, gn_head = self.grad_norms()
            torch.nn.utils.clip_grad_norm_(self.ft_params(), float(args.grad_clip))
            self.warmup(self.opt_f, step)
            self.opt_f.step()
            self.step = step
            self.tokens_seen += n_tok
            with torch.no_grad():
                z_all = np.concatenate([self.graph_f.forward_z(b, grad=False).detach().cpu().numpy()
                                        for b in batches], 0)
                s_all = self.graph_f.readout(torch.from_numpy(z_all).to(device)).cpu().numpy()
            pred = np.empty_like(s_all)
            pred[order] = s_all
            tgt = T[idx]
            rho = float(pd.Series(pred).corr(pd.Series(tgt), method="spearman"))
            step_s = time.time() - t0 - wait_s
            peak = torch.cuda.max_memory_allocated() / 2**30
            rec = {"step": step, "objective": "pointwise", "train_loss": loss_val / len(batches),
                   "spearman": rho, "lr_enc": float(self.opt_f.param_groups[0]["lr"]),
                   "grad_enc": gn_enc, "grad_norm_ln": gn_norm, "grad_ft_head": gn_head,
                   "n_charts": len(charts), "tokens": n_tok,
                   "peak_gb": peak, "step_s": step_s, "wait_s": wait_s, "skipped": skipped}
            curve.write(json.dumps(jsonable(rec)) + "\n")
            curve.flush()
            if step % 5 == 0 or step <= 3:
                log(f"step={step} pw_loss={rec['train_loss']:.5f} rho={rho:.4f} "
                    f"charts={len(charts)} tok={n_tok} peak={peak:.1f}G "
                    f"step={step_s:.1f}s wait={wait_s:.1f}s gE={gn_enc:.2f}")
            save_every = int(getattr(args, "save_every", 0) or 0)
            if save_every and step % save_every == 0 and step not in self.milestones:
                self.save_checkpoint(step)
            if step in self.milestones:
                self.milestone(step)
            del batches, charts
            if idx_n is not None:
                idx = idx_n
        curve.close()
        tp.shutdown(wait=False)
        return self.step

    def train_loop(self, target: int):
        args = self.args
        device = self.device
        curve = open(self.out / "curve.jsonl", "a", encoding="utf-8")
        ia, ib, y, w, unique = self.step_data(self.step + 1)
        tp = ThreadPoolExecutor(max_workers=1)
        fut = tp.submit(self.loader.load, self.bids_of(unique))
        skipped = 0
        for step in range(self.step + 1, target + 1):
            t0 = time.time()
            charts = fut.result()
            wait_s = time.time() - t0
            empty = [int(b) for b, s in charts if not s]
            if empty:
                raise SystemExit(f"train step {step}: charts failed to load: {empty[:10]}")
            ia_n = ib_n = y_n = w_n = uniq_n = None
            if step + 1 <= target:
                ia_n, ib_n, y_n, w_n, uniq_n = self.step_data(step + 1)
                fut = tp.submit(self.loader.load, self.bids_of(uniq_n))
            if any(len(c[1]) == 0 for c in charts):
                skipped += 1
            # pair indices are global chart indices; remap them onto the step's
            # unique chart list (charts are loaded in that order)
            pos = np.full(len(self.segs.ids["train"]), -1, dtype=np.int64)
            pos[unique] = np.arange(len(unique))
            ia_l = pos[ia]
            ib_l = pos[ib]
            if int(ia_l.min()) < 0 or int(ib_l.min()) < 0:
                raise SystemExit(f"step {step}: pair references a chart outside the step batch")
            y_eff = y
            if self.objective == "pair_soft" and self.T_train is not None:
                # aligned soft label: keep the pair structure of BT but carry the
                # chart-level oracle difficulty gap as confidence instead of a sign
                dT = self.T_train[ib] - self.T_train[ia]
                y_eff = (1.0 / (1.0 + np.exp(-dT / float(args.soft_tau)))).astype(np.float32)
            ia_t = torch.as_tensor(ia_l, device=device)
            ib_t = torch.as_tensor(ib_l, device=device)
            y_t = torch.as_tensor(y_eff, device=device)
            w_t = torch.as_tensor(w, device=device)
            micros = pack(charts, int(args.mb_tokens))
            order = [ci for micro in micros for ci in micro]
            batches = build_batches(charts, micros, device, self.nch)
            n_tokens = int(sum(int(b[2].sum().item()) for b in batches))
            n_pad = int(sum(int(b[1].numel() - b[2].sum().item()) for b in batches))
            torch.cuda.reset_peak_memory_stats()
            t_comp = time.time()
            # Head-only: frozen encoder, B head only
            if not self.skip_head_only:
                self.opt_h.zero_grad(set_to_none=True)
                z_h_pack, s_h_pack = self.graph_h.scores_nograd(batches)
                z_h = np.empty_like(z_h_pack)
                z_h[order] = z_h_pack
                s_h = self.graph_h.scores_from_z(z_h)
                loss_h = bt_loss_torch(s_h, ia_t, ib_t, y_t, w_t)
                loss_h.backward()
                gn_h = float(torch.nn.utils.clip_grad_norm_(
                    list(self.head_h.parameters()), float(args.grad_clip)))
                self.warmup(self.opt_h, step)
                self.opt_h.step()
                nll_h = float(loss_h.detach())
            else:
                gn_h = 0.0
                nll_h = float("nan")
            # Top-4 FT: two-pass replay
            self.opt_f.zero_grad(set_to_none=True)
            z_f_pack, s_f_pack = self.graph_f.scores_nograd(batches)
            s_f = np.empty_like(s_f_pack)
            s_f[order] = s_f_pack
            nll_f, a_c = bt_loss_np(s_f, ia_l, ib_l, y_eff, w)
            self.graph_f.backward_surrogate(batches, a_c[order], int(args.ckpt_tokens))
            gn_enc, gn_norm, gn_head = self.grad_norms()
            torch.nn.utils.clip_grad_norm_(self.ft_params(), float(args.grad_clip))
            self.warmup(self.opt_f, step)
            self.opt_f.step()
            self.step = step
            self.tokens_seen += n_tokens
            step_s = time.time() - t_comp
            peak = torch.cuda.max_memory_allocated() / 2**30
            mem_alloc = torch.cuda.memory_allocated() / 2**30
            rec = {"step": step, "nll_head_only": nll_h, "nll_top4_ft": nll_f,
                   "delta_batch": nll_f - nll_h,
                   "lr_head": float(self.opt_h.param_groups[0]["lr"]),
                   "lr_enc": float(self.opt_f.param_groups[0]["lr"]),
                   "lr_ft_head": (float(self.opt_f.param_groups[2]["lr"])
                                   if len(self.opt_f.param_groups) > 2 else 0.0),
                   "grad_head_only": gn_h, "grad_enc": gn_enc, "grad_norm_ln": gn_norm,
                   "grad_ft_head": gn_head,
                   "n_charts": len(charts), "tokens": n_tokens, "pad_tokens": n_pad,
                   "micro_batches": len(micros),
                   "peak_gb": peak, "alloc_gb": mem_alloc, "step_s": step_s, "wait_s": wait_s,
                   "skipped": skipped}
            curve.write(json.dumps(jsonable(rec)) + "\n")
            curve.flush()
            if step % 10 == 0 or step <= 5:
                log(f"step={step} nll_h={nll_h:.5f} nll_f={nll_f:.5f} "
                    f"charts={len(charts)} tok={n_tokens} mb={len(micros)} "
                    f"peak={peak:.1f}G step={step_s:.2f}s wait={wait_s:.2f}s "
                    f"gE={gn_enc:.3g} gH={gn_head:.3g}")
            if step in self.milestones:
                self.milestone(step)
            del batches, charts
            ia, ib, y, w = ia_n, ib_n, y_n, w_n
            unique = uniq_n if uniq_n is not None else unique
        curve.close()
        tp.shutdown(wait=False)
        return self.step



# ------------------------------------------------------------------------ stages
def resolve_spec(args):
    cfg = load_config(args.config)
    spec = ChannelSpec.from_config(cfg)
    if int(args.n_channels) <= 0:
        args.n_channels = int(spec.n_channels)
    if float(args.sigma_ms) <= 0:
        args.sigma_ms = float(cfg["data"]["gaussian_sigma_ms"])
    log(f"spec n_channels={args.n_channels} sigma_ms={args.sigma_ms} "
        f"frame_hz={int(cfg['data']['frame_hz'])}")
    return cfg, spec


def stage_check(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hd = Path(args.head_dir)
    rep = {"stage": "check", "time": time.strftime("%F %T"), "host": os.uname().nodename,
           "hashes": {}, "expected": {}}
    files = {"ckpt": Path(args.ckpt), "split_table": Path(args.split_table),
             "manifest": Path(args.manifest), "head": hd / "B/s00/head.pt",
             "w_A": hd / "A/w_A.npy", "feature_stats": hd / "feature_stats.npz",
             "emb_train": Path(args.emb_dir) / "emb_train.npz",
             "emb_val": Path(args.emb_dir) / "emb_val.npz",
             "emb_test": Path(args.emb_dir) / "emb_test.npz"}
    for k, p in files.items():
        if not Path(p).is_file():
            raise SystemExit(f"missing {k}: {p}")
        rep["hashes"][k] = sha256(Path(p))
    rep["expected"] = {"ckpt": CKPT_SHA, "split_table": SPLIT_SHA, "manifest": MANIFEST_SHA}
    rep["hash_ok"] = {k: (rep["hashes"][k] == v) for k, v in rep["expected"].items()}
    log(f"hashes ok={rep['hash_ok']}")

    tr = Trainer(args)
    ia, ib, y, w, pp = tr.pairs_val
    arc = pd.read_parquet(hd / "B/s00/scores_val.parquet")
    xa = arc.set_index("beatmap_id")["x"].reindex(tr.segs.ids["val"]).to_numpy(np.float64)
    rep["archived_val_missing"] = int(np.isnan(xa).sum())
    beta_a, _ = fit_beta(xa, ia, ib, y, w)
    rep["archived_val"] = metrics(xa, ia, ib, y, w, pp, beta_a)

    z, s, u = score_bids(tr.graph_h, "val", tr.segs.ids["val"], tr.loader,
                         int(args.eval_mb_tokens), int(args.eval_chunk), tr.device, tr.nch, tr.segs)
    x = s.astype(np.float64)
    beta_o, _ = fit_beta(x, ia, ib, y, w)
    rep["online_val"] = metrics(x, ia, ib, y, w, pp, beta_o)
    rep["online_minus_archived_record"] = rep["online_val"]["record"] - rep["archived_val"]["record"]

    emb = np.load(Path(args.emb_dir) / "emb_val.npz")
    ids = emb["ids"].astype(np.int64)
    pos = {int(b): i for i, b in enumerate(ids)}
    keep = [i for i, b in enumerate(tr.segs.ids["val"]) if int(b) in pos][:64]
    zc = emb["z"][[pos[int(tr.segs.ids["val"][i])] for i in keep]].astype(np.float32)
    cos = (u[keep] * zc).sum(1) / np.maximum(np.linalg.norm(u[keep], axis=1)
                                             * np.linalg.norm(zc, axis=1), 1e-12)
    rep["z_cached_vs_online"] = {"n": len(keep),
                                 "max_abs_u_diff": float(np.abs(u[keep] - zc).max()),
                                 "cos_median": float(np.median(cos)),
                                 "cos_min": float(cos.min())}
    write_json(out / "check.json", rep)
    log("check: " + json.dumps(jsonable({"archived": rep["archived_val"]["record"],
                                         "online": rep["online_val"]["record"],
                                         "delta": rep["online_minus_archived_record"],
                                         "z": rep["z_cached_vs_online"]})))
    tr.loader.close()
    return rep


def _trainable_state(tr):
    out = {}
    for name, ps in (("blocks", tr.block_params), ("norm", tr.norm_params)):
        for i, p in enumerate(ps):
            out[f"{name}.{i}"] = p
    return out


def stage_align(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = Trainer(args)
    segs = tr.segs
    ids = segs.ids["train"]
    tok = segs.tokens["train"]
    single = sorted([b for b in ids if len(segs.segs["train"][b]) == 1], key=lambda b: tok[b])
    multi = [b for b in ids if len(segs.segs["train"][b]) == 2 and tok[b] <= 6000]
    # small charts keep the FP32 direct-backward reference inside one graph
    pick = multi[:2] + single[:6]
    charts = tr.loader.load(pick)
    ia = np.array([0, 1, 2, 3, 4, 0], np.int32)
    ib = np.array([1, 2, 3, 4, 5, 1], np.int32)
    y = np.array([1.0, 0.0, 1.0, 0.5, 1.0, 0.5], np.float32)
    w = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], np.float32)
    charts = [(b, s) for b, s in charts]
    micros = pack(charts, 10**9)
    batches = build_batches(charts, micros, tr.device, tr.nch)
    order = [ci for micro in micros for ci in micro]
    o_t = torch.as_tensor(order, device=tr.device)
    ia_t = torch.as_tensor(ia, device=tr.device)
    ib_t = torch.as_tensor(ib, device=tr.device)
    y_t = torch.as_tensor(y, device=tr.device)
    w_t = torch.as_tensor(w, device=tr.device)
    rep = {"stage": "align", "time": time.strftime("%F %T"), "n_charts": len(charts),
           "n_pairs": int(len(y)), "charts": [int(b) for b in pick]}

    # 1) step-0 arm parity under the same batches
    zh_p, sh_p = tr.graph_h.scores_nograd(batches)
    zf_p, sf_p = tr.graph_f.scores_nograd(batches)
    zh, sh = zh_p[order], sh_p[order]
    zf, sf = zf_p[order], sf_p[order]
    rep["step0_arm_parity"] = {"score_max_abs": float(np.abs(sh - sf).max()),
                               "z_max_abs": float(np.abs(zh - zf).max()),
                               "target": 1e-6}
    # 2) grad/no-grad path parity (pass-1 vs pass-2 numerics)
    zg_p = np.concatenate([tr.graph_f.forward_z(b, grad=True).detach().cpu().numpy()
                           for b in batches], 0)
    zg = zg_p[order]
    rep["pass1_vs_pass2_z_max_abs"] = float(np.abs(zg - zf).max())

    def glist(params):
        return [p.grad.detach().cpu().numpy().astype(np.float64) if p.grad is not None else None
                for p in params]

    def relerr(a, b):
        num = den = 0.0
        for x, y in zip(a, b):
            if x is None or y is None:
                continue
            num += float(np.sum((x - y) ** 2))
            den += float(np.sum(x ** 2))
        return math.sqrt(num) / max(math.sqrt(den), 1e-30)

    # 3) FP32 direct vs two-pass replay
    gf = Graph(tr.enc_f, tr.head_f, tr.w, tr.mu, tr.sd, tr.device, amp=False)
    tr.opt_f.zero_grad(set_to_none=True)
    zs = [gf.forward_z(b, grad=True) for b in batches]
    z_cat = torch.cat(zs, 0)[o_t]
    s_cat = gf.readout(z_cat)
    loss_direct = bt_loss_torch(s_cat, ia_t, ib_t, y_t, w_t)
    loss_direct.backward()
    m_direct = {"blocks": glist(tr.block_params), "norm": glist(tr.norm_params),
                "head": glist(list(tr.head_f.parameters()))}

    tr.opt_f.zero_grad(set_to_none=True)
    z2_p, s2_p = gf.scores_nograd(batches)
    z2, s2 = z2_p[order], s2_p[order]
    nll2, a2 = bt_loss_np(s2, ia, ib, y, w)
    gf.backward_surrogate(batches, a2[order], 10**9)
    m_twopass = {"blocks": glist(tr.block_params), "norm": glist(tr.norm_params),
                 "head": glist(list(tr.head_f.parameters()))}

    rep["fp32_gradient_alignment"] = {
        "score_max_abs": float(np.abs(s2 - s_cat.detach().cpu().numpy()).max()),
        "loss_direct": float(loss_direct.detach()), "loss_twopass": float(nll2),
        "grad_rel_err_blocks": relerr(m_direct["blocks"], m_twopass["blocks"]),
        "grad_rel_err_norm": relerr(m_direct["norm"], m_twopass["norm"]),
        "grad_rel_err_head": relerr(m_direct["head"], m_twopass["head"]),
        "target_score": 1e-5, "target_grad": 1e-4}

    # 4) frozen parameters stay gradient-free
    frozen = [p for n, p in tr.enc_f.named_parameters()
              if not p.requires_grad]
    rep["frozen_grad_max"] = float(max([p.grad.abs().max().item() if p.grad is not None else 0.0
                                        for p in frozen] or [0.0]))
    rep["trainable_counts"] = {"blocks": len(tr.block_params), "norm": len(tr.norm_params),
                               "frozen": len(frozen)}

    # 5) global tokens carry no B gradient
    tr.opt_f.zero_grad(set_to_none=True)
    tr.enc_f.student_globals.requires_grad_(True)
    zg2 = gf.forward_z(batches[0], grad=True)
    sg2 = gf.readout(zg2)
    sg2.sum().backward()
    gg = tr.enc_f.student_globals.grad
    rep["global_token_grad_max"] = float(gg.abs().max().item()) if gg is not None else 0.0
    tr.enc_f.student_globals.requires_grad_(False)
    tr.enc_f.student_globals.grad = None

    # 6) checkpointing path parity on the longest multi-segment chart
    big = max(ids, key=lambda b: segs.tokens["train"][b])
    loaded = tr.loader.load([big])
    mb = build_batches(loaded, [[0]], tr.device, tr.nch)
    z_ckpt = tr.graph_f.forward_z(mb[0], grad=True, ckpt=True).detach().cpu().numpy()
    ck = {"chart": int(big), "tokens": int(segs.tokens["train"][big])}
    try:
        z_plain = tr.graph_f.forward_z(mb[0], grad=True).detach().cpu().numpy()
        ck["max_abs_z_diff_plain_vs_ckpt"] = float(np.abs(z_plain - z_ckpt).max())
    except torch.cuda.OutOfMemoryError:
        ck["max_abs_z_diff_plain_vs_ckpt"] = None
        ck["plain"] = "oom"
        torch.cuda.empty_cache()
    finally:
        tr.opt_f.zero_grad(set_to_none=True)
    rep["ckpt_path"] = ck

    # 7) BF16 finite + short descent check
    tr.opt_f.zero_grad(set_to_none=True)
    losses = []
    for k in range(3):
        z_b_p, s_b_p = tr.graph_f.scores_nograd(batches)
        s_b = s_b_p[order]
        nll_b, a_b = bt_loss_np(s_b, ia, ib, y, w)
        tr.graph_f.backward_surrogate(batches, a_b[order], 10**9)
        torch.nn.utils.clip_grad_norm_(tr.block_params + tr.norm_params
                                       + list(tr.head_f.parameters()), 1.0)
        tr.opt_f.step()
        tr.opt_f.zero_grad(set_to_none=True)
        losses.append(float(nll_b))
    rep["bf16_short_steps"] = {"losses": losses, "finite": bool(np.all(np.isfinite(losses))),
                               "changed": bool(float(tr.param_drift()["blocks_5_8"]) > 0.0)}
    write_json(out / "align.json", rep)
    log("align: " + json.dumps(jsonable({k: rep[k] for k in ("step0_arm_parity",
                                                            "fp32_gradient_alignment",
                                                            "frozen_grad_max", "global_token_grad_max")})))
    tr.loader.close()
    return rep


def stage_profile(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = Trainer(args)
    segs = tr.segs
    ids = segs.ids["train"]
    tok = segs.tokens["train"]
    single = [b for b in ids if len(segs.segs["train"][b]) == 1]
    rep = {"stage": "profile", "time": time.strftime("%F %T"), "buckets": {}, "steps": None}
    buckets = []
    for target in (8192, 16384, 21000):
        b = min(single, key=lambda x: abs(tok[x] - target))
        buckets.append(("single_%d" % target, b))
    big = max(ids, key=lambda b: tok[b])
    buckets.append(("longest_multiseg", big))
    for name, b in buckets:
        loaded = tr.loader.load([b])
        mb = build_batches(loaded, [[0]], tr.device, tr.nch)
        info = {"chart": int(b), "segments": len(segs.segs["train"][b]),
                "tokens": int(tok[b])}
        for tag, ckpt in (("plain", False), ("ckpt", True)):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                torch.cuda.synchronize()
                t0 = time.time()
                z = tr.graph_f.forward_z(mb[0], grad=True, ckpt=ckpt)
                s = tr.graph_f.readout(z)
                s.sum().backward()
                torch.cuda.synchronize()
                info[tag] = {"ok": True, "s": time.time() - t0,
                             "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
                tr.opt_f.zero_grad(set_to_none=True)
            except torch.cuda.OutOfMemoryError:
                info[tag] = {"ok": False, "error": "oom"}
                tr.opt_f.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            if not info[tag].get("ok", False) and not ckpt:
                continue
        rep["buckets"][name] = info
        log(f"profile {name}: {json.dumps(jsonable(info))}")
    # stable 20-step timing in a scratch directory
    scratch = out / "scratch20"
    scratch.mkdir(parents=True, exist_ok=True)
    if (scratch / "curve.jsonl").exists():
        (scratch / "curve.jsonl").unlink()
    tr.out = scratch
    tr.milestones = []
    tr.train_loop(int(args.profile_steps))
    rows = [json.loads(l) for l in open(scratch / "curve.jsonl")]
    st = np.asarray([r["step_s"] for r in rows[2:]], np.float64)
    wt = np.asarray([r["wait_s"] for r in rows[2:]], np.float64)
    rep["steps"] = {"n": int(len(rows)), "step_s_mean": float(st.mean()),
                    "step_s_p90": float(np.percentile(st, 90)),
                    "wait_s_mean": float(wt.mean()), "wait_s_p90": float(np.percentile(wt, 90)),
                    "peak_gb": float(max(r["peak_gb"] for r in rows)),
                    "mb_tokens": int(args.mb_tokens),
                    "tokens_mean": float(np.mean([r["tokens"] for r in rows]))}
    write_json(out / "profile.json", rep)
    log("profile steps: " + json.dumps(jsonable(rep["steps"])))
    tr.loader.close()
    return rep


def stage_train(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = Trainer(args)
    if args.resume:
        prev = sorted(int(p.name.split("_")[1]) for p in out.glob("step_*")
                      if (p / "state.pt").exists() and int(p.name.split("_")[1]) < args.steps)
        if prev:
            tr.load_checkpoint(prev[-1])
    if not (out / "step_000000").exists():
        tr.milestone(0)
    if not (out / "run_config.json").exists():
        write_json(out / "run_config.json", {k: v for k, v in vars(args).items()})
        write_json(out / "prereg.json", {
            "pair_seed": args.pair_seed, "batch_pairs": args.batch_pairs,
            "head_lr": args.head_lr, "enc_lr": args.enc_lr, "warmup": args.warmup,
            "grad_clip": args.grad_clip, "mb_tokens": args.mb_tokens,
            "ckpt_tokens": args.ckpt_tokens, "milestones": tr.milestones,
            "continue_rule": "plan 2026-12-08 §4 (200/500 gates on val delta NLL)",
            "primary": "test record NLL delta at the locked common endpoint"})
    tr.run(int(args.steps))
    last = int(args.steps)
    if last in tr.milestones and not (out / f"step_{last:06d}" / "top4_ft" / "scores_val.parquet").exists():
        tr.milestone(last)
    write_json(out / "train_state.json", {"step": tr.step, "tokens": tr.tokens_seen,
                                          "time": time.strftime("%F %T")})
    tr.loader.close()
    return tr.step


# ------------------------------------------------------------------- decisions
def _val_delta(steps_dir: Path, arm_a: str, arm_b: str, segs, pairs, cl, n_cl, step: int,
               reps: int, seed: int = 0):
    xa = pd.read_parquet(steps_dir / f"step_{step:06d}" / arm_a / "scores_val.parquet")
    xb = pd.read_parquet(steps_dir / f"step_{step:06d}" / arm_b / "scores_val.parquet")
    ids = segs.ids["val"]
    va = xa.set_index("beatmap_id")["x"].reindex(ids).to_numpy(np.float64)
    vb = xb.set_index("beatmap_id")["x"].reindex(ids).to_numpy(np.float64)
    ia, ib, y, w, pp = pairs
    ba, _ = fit_beta(va, ia, ib, y, w)
    bb, _ = fit_beta(vb, ia, ib, y, w)

    def loss(x, beta):
        d = beta * (x[ib] - x[ia])
        return np.logaddexp(0.0, d) - y * d

    la, lb = loss(va, ba), loss(vb, bb)
    point = float((w * lb).sum() / w.sum() - (w * la).sum() / w.sum())
    sw = np.bincount(cl, weights=w, minlength=n_cl)
    sla = np.bincount(cl, weights=w * la, minlength=n_cl)
    slb = np.bincount(cl, weights=w * lb, minlength=n_cl)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(reps):
        pick = rng.integers(0, n_cl, size=n_cl)
        den = sw[pick].sum()
        deltas.append(float(slb[pick].sum() / den - sla[pick].sum() / den))
    deltas = np.asarray(deltas)
    return {"step": int(step), "beta_head_only": float(ba), "beta_top4_ft": float(bb),
            "nll_head_only": float((w * la).sum() / w.sum()),
            "nll_top4_ft": float((w * lb).sum() / w.sum()),
            "delta": point,
            "ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]}


def stage_decide(args):
    out = Path(args.out)
    segs = Segments(Path(args.manifest))
    df = pd.read_parquet(args.split_table)
    vdf = df[df.split == "val"]
    pairs = pair_arrays(vdf, segs.index["val"], 0, 0)
    tab = vdf[vdf.beatmap_id.isin(set(segs.ids["val"]))].reset_index(drop=True)
    cl, n_cl = cluster_labels(tab, pairs[4])
    avail = sorted(int(p.name.split("_")[1]) for p in out.glob("step_*")
                   if (p / "milestone.json").exists())
    res = {"stage": "decide", "time": time.strftime("%F %T"), "available": avail,
           "at": int(args.at), "deltas": {}}
    for s in [100, 200, 500]:
        if s in avail:
            res["deltas"][s] = _val_delta(out, "head_only", "top4_ft", segs, pairs, cl, n_cl,
                                          s, int(args.reps), int(args.seed))
    at = int(args.at)
    d = {s: v for s, v in res["deltas"].items()}
    if at == 200:
        d100, d200 = d.get(100), d.get(200)
        if d100 is None or d200 is None:
            raise SystemExit("decide at 200 needs steps 100 and 200")
        degraded = (d100["delta"] >= 0.002 and d200["delta"] >= 0.002) or \
                   (d200["delta"] >= 0.002 and d200["ci95"][0] > 0.0)
        gains = d200["delta"] <= -0.001 and (d100["delta"] < 0.0 or d200["ci95"][1] < 0.0)
        if degraded:
            res["decision"] = {"stop_at": 200, "resume_to": None, "reason": "degraded"}
        elif gains:
            res["decision"] = {"stop_at": None, "resume_to": 500, "reason": "gain_at_200"}
        else:
            res["decision"] = {"stop_at": 200, "resume_to": None, "reason": "insufficient_signal"}
    elif at == 500:
        d200, d500 = d.get(200), d.get(500)
        if d500 is None:
            raise SystemExit("decide at 500 needs step 500")
        if d500["delta"] <= -0.002 and (d200 is None or d500["delta"] <= d200["delta"] - 0.001):
            res["decision"] = {"stop_at": None, "resume_to": 1000, "reason": "gain_at_500"}
        else:
            res["decision"] = {"stop_at": 500, "resume_to": None, "reason": "no_further_gain"}
    else:
        raise SystemExit("--at must be 200 or 500")
    write_json(out / f"decision_at_{at}.json", res)
    log("decide: " + json.dumps(jsonable(res.get("decision"))))
    log("deltas: " + json.dumps(jsonable({s: {"delta": v["delta"], "ci": v["ci95"]}
                                          for s, v in d.items()})))
    return res


# --------------------------------------------------------------------- finalize
def score_split_for(tr: Trainer, step: int, arm: str, split: str, tag_dir: Path):
    d = tr.out / f"step_{step:06d}"
    arm_dir = d / arm
    if not (d / "milestone.json").exists():
        raise SystemExit(f"missing milestone {d}")
    if not (arm_dir / "scores_val.parquet").exists():
        raise SystemExit(f"missing val scores in {arm_dir}")
    # load checkpoint for this step/arm
    ck = torch.load(d / "top4_ft" / "encoder.pt", map_location="cpu", weights_only=False)
    if arm == "top4_ft":
        tr.enc_f.load_state_dict(ck["model"], strict=True)
        tr.head_f.load_state_dict(ck["head"], strict=True)
        graph = tr.graph_f
    else:
        ckh = torch.load(d / "head_only" / "head.pt", map_location="cpu", weights_only=False)
        tr.head_h.load_state_dict(ckh["head"], strict=True)
        graph = tr.graph_h
    z, s, u = score_bids(graph, split, tr.segs.ids[split], tr.loader,
                         int(tr.args.eval_mb_tokens), int(tr.args.eval_chunk),
                         tr.device, tr.nch, tr.segs)
    tag_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"beatmap_id": np.asarray(tr.segs.ids[split], np.int64),
                  "x": s.astype(np.float64)}).to_parquet(tag_dir / f"scores_{split}.parquet",
                                                         index=False)
    return s


def run_bootstrap(args, out: Path, name: str):
    d = out
    cmd = [sys.executable, str(REPO / "scripts/paired_bootstrap_scores.py"),
           "--split-table", str(args.split_table),
           "--score", f"head_only={d}/head_only/scores_val.parquet,{d}/head_only/scores_test.parquet",
           "--score", f"top4_ft={d}/top4_ft/scores_val.parquet,{d}/top4_ft/scores_test.parquet",
           "--ref", "head_only", "--reps", str(int(args.reps)),
           "--out", str(out / f"paired_{name}.json")]
    log("bootstrap: " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def stage_finalize(args):
    out = Path(args.out)
    tr = Trainer(args)
    avail = sorted(int(p.name.split("_")[1]) for p in out.glob("step_*")
                   if (p / "milestone.json").exists())
    step = int(args.final_step) if args.final_step else max(avail)
    if step not in avail:
        raise SystemExit(f"final step {step} has no milestone (available {avail})")
    fin = out / "final"
    for arm in ("head_only", "top4_ft"):
        (fin / arm).mkdir(parents=True, exist_ok=True)
        shutil_copy = (out / f"step_{step:06d}" / arm / "scores_val.parquet")
        (fin / arm / "scores_val.parquet").write_bytes(shutil_copy.read_bytes())
        score_split_for(tr, step, arm, "test", fin / arm)
        # test metrics with the arm's val beta
        xv = pd.read_parquet(fin / arm / "scores_val.parquet").set_index("beatmap_id")["x"]
        xt = pd.read_parquet(fin / arm / "scores_test.parquet").set_index("beatmap_id")["x"]
        ia, ib, y, w, pp = tr.pairs_val
        xva = xv.reindex(tr.segs.ids["val"]).to_numpy(np.float64)
        beta, _ = fit_beta(xva, ia, ib, y, w)
        it, jt, yt, wt, ppt = tr.pairs_test
        xta = xt.reindex(tr.segs.ids["test"]).to_numpy(np.float64)
        mtest = metrics(xta, it, jt, yt, wt, ppt, beta)
        write_json(fin / arm / "metrics_test.json", mtest)
        log(f"final {arm} step={step}: test record={mtest['record']:.6f} beta={beta:.4f}")
    # paired bootstrap on val/test score tables (same protocol as recent runs)
    run_bootstrap(args, fin, "endpoint")

    # val-best secondary readout
    vb = {}
    for arm in ("head_only", "top4_ft"):
        best = None
        for s in avail:
            if s == 0:
                continue
            m = json.loads((out / f"step_{s:06d}" / arm / "metrics_val.json").read_text())
            rec = float(m["record"])
            if best is None or rec < best[1] - 1e-12:
                best = (s, rec)
        vb[arm] = best
    if vb["head_only"] is not None:
        vdir = out / "valbest"
        for arm in ("head_only", "top4_ft"):
            s = vb[arm][0]
            (vdir / arm).mkdir(parents=True, exist_ok=True)
            (vdir / arm / "scores_val.parquet").write_bytes(
                (out / f"step_{s:06d}" / arm / "scores_val.parquet").read_bytes())
            score_split_for(tr, s, arm, "test", vdir / arm)
        run_bootstrap(args, vdir, "valbest")
        # test metrics for val-best
        for arm in ("head_only", "top4_ft"):
            s = vb[arm][0]
            xv = pd.read_parquet(vdir / arm / "scores_val.parquet").set_index("beatmap_id")["x"]
            xt = pd.read_parquet(vdir / arm / "scores_test.parquet").set_index("beatmap_id")["x"]
            ia, ib, y, w, pp = tr.pairs_val
            xva = xv.reindex(tr.segs.ids["val"]).to_numpy(np.float64)
            beta, _ = fit_beta(xva, ia, ib, y, w)
            it, jt, yt, wt, ppt = tr.pairs_test
            xta = xt.reindex(tr.segs.ids["test"]).to_numpy(np.float64)
            mtest = metrics(xta, it, jt, yt, wt, ppt, beta)
            write_json(vdir / arm / "metrics_test.json",
                       {**mtest, "val_best_step": s, "val_best_record": vb[arm][1]})
    write_json(out / "final_summary.json", {
        "endpoint_step": step,
        "val_best": {k: {"step": v[0], "val_record": v[1]} for k, v in vb.items() if v},
        "endpoint_paired": json.loads((fin / "paired_endpoint.json").read_text())
        if (fin / "paired_endpoint.json").exists() else None,
        "valbest_paired": json.loads((out / "valbest" / "paired_valbest.json").read_text())
        if (out / "valbest" / "paired_valbest.json").exists() else None})
    tr.loader.close()
    log("finalize done")
    return step


# ------------------------------------------------------------------------- main
def add_common(p):
    for k, v in DEFAULTS.items():
        p.add_argument("--" + k.replace("_", "-"), dest=k, default=v)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--worker-cache", type=int, default=64)
    p.add_argument("--n-channels", type=int, default=20)
    p.add_argument("--sigma-ms", type=float, default=-1.0,
                   help="gaussian sigma for the roll; <=0 reads the config value")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pair-seed", type=int, default=0)
    p.add_argument("--batch-pairs", type=int, default=64)
    p.add_argument("--train-pairs", type=int, default=2_000_000)
    p.add_argument("--head-lr", type=float, default=3e-4)
    p.add_argument("--enc-lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--mb-tokens", type=int, default=32768)
    p.add_argument("--eval-mb-tokens", type=int, default=131072)
    p.add_argument("--eval-chunk", type=int, default=256)
    p.add_argument("--ckpt-tokens", type=int, default=98304)
    p.add_argument("--milestones", default="0,50,100,200")
    p.add_argument("--monitor-pairs", type=int, default=256)
    p.add_argument("--head-mode", default="train_single",
                   choices=["train_single", "frozen_single", "frozen_ens10"])
    p.add_argument("--skip-head-only", action="store_true")
    p.add_argument("--ens-heads", type=int, default=10)
    p.add_argument("--objective", default="bt", choices=["bt", "pointwise", "pair_soft"])
    p.add_argument("--soft-tau", type=float, default=1.0)
    p.add_argument("--target-col", default="loss")
    p.add_argument("--target-kind", default="loss", choices=["loss", "rank"])
    p.add_argument("--center", default="player", choices=["player", "player_sd", "none"])
    p.add_argument("--target-shrink", type=float, default=5.0)
    p.add_argument("--charts-per-step", type=int, default=420)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--reps", type=int, default=2000)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("check", "align", "profile", "train", "decide", "finalize"):
        sp = sub.add_parser(name)
        add_common(sp)
        if name == "train":
            sp.add_argument("--steps", type=int, default=200)
            sp.add_argument("--resume", action="store_true")
        elif name == "profile":
            sp.add_argument("--profile-steps", type=int, default=20)
        elif name == "decide":
            sp.add_argument("--at", type=int, default=200)
        elif name == "finalize":
            sp.add_argument("--final-step", type=int, default=0)
    args = ap.parse_args(argv)
    if args.stage == "decide":
        # decide does not need the models / spec
        return stage_decide(args)
    resolve_spec(args)
    log(f"args={json.dumps({k: str(v) for k, v in vars(args).items()}, sort_keys=True)}")
    if args.stage == "check":
        return stage_check(args)
    if args.stage == "align":
        return stage_align(args)
    if args.stage == "profile":
        return stage_profile(args)
    if args.stage == "train":
        return stage_train(args)
    if args.stage == "finalize":
        return stage_finalize(args)
    raise SystemExit(f"unknown stage {args.stage}")


if __name__ == "__main__":
    main()
    raise SystemExit(0)

