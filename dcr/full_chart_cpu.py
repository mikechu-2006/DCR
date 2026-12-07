"""Pure-PyTorch CPU forward for FullChartModel (sparse local+global).

FlexAttention on CPU either materialises the full N x N score matrix (unfused) or
needs torch.compile, whose inductor codegen currently fails for long sequences
(cur_kvSplitSize bug).  This module reimplements the sparse forward with an
explicit banded attention so extraction can run on CPU nodes.

Supports the L layout (chart tokens read local windows only, global tokens read
everything) and the G layout (chart tokens additionally read all global keys).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _banded_attn(q, k, v, valid_len, window: int, qblock: int = 512):
    """q,k,v: (B,H,N,Dh); local +/-window attention, keys outside [0,valid_len) masked."""
    B, H, N, Dh = q.shape
    dev = q.device
    kp = F.pad(k, (0, 0, window, window))
    vp = F.pad(v, (0, 0, window, window))
    out = torch.empty_like(q)
    for s in range(0, N, qblock):
        e = min(s + qblock, N)
        qs = q[:, :, s:e]
        ks = kp[:, :, s:e + 2 * window]
        vs = vp[:, :, s:e + 2 * window]
        pos = torch.arange(s - window, e + window, device=dev)
        qpos = torch.arange(s, e, device=dev)
        band = (qpos[:, None] - pos[None, :]).abs() <= window
        inr = (pos[None, :] >= 0) & (pos[None, :] < valid_len[:, None])
        mask = band[None, None, :, :] & inr[:, None, None, :]
        sc = torch.matmul(qs, ks.transpose(-2, -1)) / math.sqrt(Dh)
        sc = sc.masked_fill(~mask, -1e30)
        out[:, :, s:e] = torch.matmul(torch.softmax(sc, dim=-1), vs)
    return out


def _block(blk, x, valid_len, total: int, n_global: int, feedback: bool, window: int):
    h = blk.norm1(x)
    w = blk.self_attn.in_proj_weight
    b = blk.self_attn.in_proj_bias
    qkv = F.linear(h, w, b)
    q, k, v = qkv.chunk(3, dim=-1)
    B, N, D = q.shape
    H = blk.self_attn.num_heads
    Dh = D // H
    q = q.view(B, N, H, Dh).transpose(1, 2)
    k = k.view(B, N, H, Dh).transpose(1, 2)
    v = v.view(B, N, H, Dh).transpose(1, 2)
    if n_global > 0 and N > total:
        qc, qg = q[:, :, :total], q[:, :, total:]
        kc, vc = k[:, :, :total], v[:, :, :total]
        ac = _banded_attn(qc, kc, vc, valid_len, window)
        if feedback:
            # chart queries may read all global keys in addition to the local band
            kg = k[:, :, total:]
            vg = v[:, :, total:]
            scg = torch.matmul(qc, kg.transpose(-2, -1)) / math.sqrt(Dh)
            scg = torch.softmax(scg, dim=-1)
            ac = ac + torch.matmul(scg, vg)
        sc = torch.matmul(qg, k.transpose(-2, -1)) / math.sqrt(Dh)
        kv = torch.arange(N, device=x.device)[None, :] < valid_len[:, None]
        kv[:, total:] = True
        sc = sc.masked_fill(~kv[:, None, None, :], -1e30)
        ag = torch.matmul(torch.softmax(sc, dim=-1), v)
        a = torch.cat([ac, ag], dim=2)
    else:
        a = _banded_attn(q, k, v, valid_len, window)
    a = a.transpose(1, 2).reshape(B, N, D)
    x = x + blk.self_attn.out_proj(a)
    h = blk.norm2(x)
    x = x + blk.linear2(F.gelu(blk.linear1(h)))
    return x


@torch.no_grad()
def forward_student_cpu(model, x, valid_len):
    f = model._features(x, None)
    B, total, _ = f.shape
    for i, blk in enumerate(model.blocks):
        if i == model.local_layers and model.global_tokens > 0:
            f = torch.cat([f, model.student_globals.expand(B, -1, -1)], dim=1)
        window = (model.window if i < model.local_layers
                  else getattr(model, "upper_window", model.window))
        f = _block(blk, f, valid_len, total, model.global_tokens,
                   model.global_feedback, window)
    out = model.norm(f)
    glob = out[:, total:] if model.global_tokens > 0 else None
    return out[:, :total], glob, []
