"""H60 width control. Match padded training matrix FLOPs separately in S and H60.

The reference convention is scripts.cnn_sv35_cost. Count packed window pairs,
QK recomputation in Flash backward, and complete replayed forward passes. Do not
charge validation, optimizer/pointwise ops, or device-specific tile rounding.
"""

from __future__ import annotations

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from dcr import cnn_rf_attention as attention
from scripts import cnn_sv35_cost as cost, cnn_sv35_train as base

WIDTHS = (96, 128)


def _packed(q, k, v, valid, radius):
    """Same packed Flash kernel as H60, with the head dimension taken from q."""
    cu = F.pad(valid.sum(1).cumsum(0, dtype=torch.int32), (1, 0))
    idx = valid.flatten().nonzero().flatten()
    packed = [x.flatten(0, 1).index_select(0, idx) for x in (q, k, v)]
    out = attention._FlashWindow.apply(*packed, cu, valid.size(1), radius)
    padded = q.new_zeros(valid.numel(), *q.shape[2:])
    return padded.index_copy_(0, idx, out).view_as(q)


class _HiddenAttention(nn.Module):
    """H60 hidden-only path with four RoPE heads and a 2x feed-forward layer."""

    def __init__(self, width, radius, stats):
        super().__init__()
        self.radius, self.use_raw = radius, False
        for name in ("mean", "std"):
            value = torch.tensor(stats[name], dtype=torch.float32)
            self.register_buffer(
                name, value if name == "mean" else value.clamp_min(1e-6)
            )
        half_head = width // 8
        self.register_buffer(
            "freq",
            10000.0 ** (-torch.arange(half_head, dtype=torch.float32) / half_head),
            persistent=False,
        )
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
        )
        for layer in (self.out, self.ffn[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, h, x, lengths):
        del x  # ReceptiveCNN passes the raster to both paths. H60 only reads h.
        b, t, width = h.shape
        pos = torch.arange(t, device=h.device)
        valid = pos[None, :] * 2 < lengths[:, None]
        z = self.norm1(h.masked_fill(~valid[..., None], 0.0))
        q, k, v = self.qkv(z).view(b, t, 3, 4, width // 4).unbind(2)
        theta = pos[:, None, None] * self.freq
        cos, sin = theta.cos(), theta.sin()
        q, k = attention._rotate(q, cos, sin), attention._rotate(k, cos, sin)
        kernel = (
            _packed
            if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
            else attention._chunked
        )
        a = kernel(q, k, v, valid, self.radius)
        y = (h + self.out(a.flatten(2))).masked_fill(~valid[..., None], 0.0)
        return (y + self.ffn(y)).masked_fill(~valid[..., None], 0.0)


def make(arm, seed, stats, width):
    """Preserve NoSV, 64-channel stem, OD readout, geometry and identity insertion."""
    if arm not in ("S", "H60") or width not in WIDTHS:
        raise ValueError((arm, width))
    model = base.NoSV(arm, seed, stats)
    if width == 96:
        return model
    local = model.local
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        # Advance past the original LocalCNN stem draws, as for width 96.
        nn.Conv1d(20, 64, 5, padding=2)
        nn.Conv1d(64, 64, 5, padding=2)
        local.conv3 = nn.Conv1d(64, width, 5, padding=2, stride=2)
        local.norm = nn.LayerNorm(width)
        for block, d in zip(local.blocks, model.dilations, strict=True):
            block.norm = nn.LayerNorm(width)
            block.temporal = nn.Conv1d(width, width, 3, dilation=d, padding=d)
            block.point = nn.Linear(width, width)
        local.head = nn.Linear(width, 1)
        if arm == "H60":
            torch.default_generator.manual_seed(seed + 1)
            model.attention = _HiddenAttention(width, model.radius, stats)
    return model


def _arch(width):
    model = make("H60", 0, {"mean": [0.0] * 20, "std": [1.0] * 20}, width)
    local, attn = model.local, model.attention
    if model.field != 6001 or attn.radius != cost.RADII["H60"] or attn.use_raw:
        raise ValueError("Wrong attention geometry")
    weights = dict(
        conv1=2 * local.conv1.weight.numel(),
        conv2=2 * local.conv2.weight.numel(),
        conv3=local.conv3.weight.numel(),
        blocks=sum(
            b.temporal.weight.numel() + b.point.weight.numel() for b in local.blocks
        ),
        head=local.head.weight.numel(),
        projections=attn.qkv.weight.numel() + attn.out.weight.numel(),
        ffn=attn.ffn[1].weight.numel() + attn.ffn[3].weight.numel(),
    )
    return dict(
        width=width,
        params=sum(p.numel() for p in model.parameters()),
        mac_per_padded_token=weights,
    )


def _stage(plan, frames, hybrid, arch, reference):
    name = "H60" if hybrid else "S_warm"
    radii = {"H60": cost.RADII["H60"]} if hybrid else {}

    def row(a, counts):
        return cost.training_row(a, 0, name, counts)

    def flops(a, counts):
        return int(row(a, counts)["train_flash_estimate_flop"])

    batches = []
    total = Counter()
    for ids, ia, *_ in plan:
        counts = cost.batch_stats(frames, ids, radii)
        counts.update(steps=1, comparisons=len(ia))
        total.update(counts)
        batches.append(counts)
    target = flops(reference, total)
    selected = Counter()
    actual, next_step = 0, 0
    for counts in batches:
        step = flops(arch, counts)
        if actual + step > target:
            next_step = step
            break
        actual += step
        selected.update(counts)
    if not selected or actual != flops(arch, selected):
        raise ValueError("Invalid FLOP accounting")
    chosen = plan[: selected["steps"]]
    summary = row(arch, selected)
    meta = dict(
        target_flops=target,
        flops=actual,
        delta_flops=actual - target,
        ratio=actual / target,
        next_step_flops=next_step,
        steps=len(chosen),
        pairs=selected["comparisons"],
        padded_tokens=int(selected["padded"]),
        valid_tokens=int(selected["valid"]),
        position_pairs=int(selected[name]),
        replay_steps=selected["replays"],
        replay_flops=int(summary["replay_forward_flop"]),
        backward_qk_flops=int(summary["backward_qk_recompute_flop"]),
        sha256=base.train.plan_digest(chosen),
    )
    return chosen, meta


def plans(ctx, width):
    """Longest whole-batch prefix in each stage under that stage's original cap."""
    cache, _, _, plan, _, cfg = ctx
    (k, _), (n, _) = base.schedules()[cfg["seed"]]
    if (
        len(plan) != n
        or base.train.plan_digest(plan) != cfg["schedule_sha256"]
        or cfg["max_frames"] != cost.MAX_FRAMES
    ):
        raise ValueError("Unrecognized parent plan or padding policy")
    reference, arch = cost.architecture(), _arch(width)
    warm, w = _stage(plan[:k], cache.frames, False, arch, reference)
    joint, j = _stage(plan[k:], cache.frames, True, arch, reference)
    actual = w["flops"] + j["flops"]
    target = w["target_flops"] + j["target_flops"]
    meta = dict(
        width=width,
        params=arch["params"],
        target_flops=target,
        flops=actual,
        delta_flops=actual - target,
        ratio=actual / target,
        warm=w,
        joint=j,
    )
    return warm, joint, meta
