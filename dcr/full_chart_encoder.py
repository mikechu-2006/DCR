"""Full-chart transformer with dense or local+global attention.

Both variants consume 50 Hz tokens from a 20-channel 100 Hz piano roll.  The
sparse variant keeps the first local_layers blocks local (+/- window) and
then appends global_tokens learnable vectors for the remaining blocks.
global_feedback controls whether ordinary chart tokens may read the global
vectors (G) or only the globals may read the chart (L).
"""
from __future__ import annotations

import copy
import math
import os

import torch
import torch.nn.functional as F
from torch import nn

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention as _raw_flex
except Exception as exc:  # pragma: no cover
    create_block_mask = _raw_flex = None
    _FLEX_IMPORT_ERROR = exc
else:
    _FLEX_IMPORT_ERROR = None

_COMPILED_FLEX = None
_COMPILED_CBM = None


def _flex_kernel(q, k, v, block_mask):
    return _raw_flex(q, k, v, block_mask=block_mask)


def _flex_attn(q, k, v, block_mask):
    global _COMPILED_FLEX
    if q.is_cuda and os.environ.get("DCR_FLEX_COMPILE", "1") == "1":
        if _COMPILED_FLEX is None:
            _COMPILED_FLEX = torch.compile(_flex_kernel, dynamic=True)
        return _COMPILED_FLEX(q, k, v, block_mask)
    return _raw_flex(q, k, v, block_mask=block_mask)


class SinusoidalPE(nn.Module):
    def __init__(self, dim: int, max_len: int):
        super().__init__()
        pe = torch.zeros(int(max_len), int(dim))
        pos = torch.arange(0, int(max_len), dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"sequence {x.size(1)} > max_frames {self.pe.size(1)}")
        return x + self.pe[:, : x.size(1)].to(dtype=x.dtype)


class ConvStem(nn.Module):
    """20-channel 100 Hz piano roll -> 50 Hz token features."""

    def __init__(self, in_channels: int = 20, hidden: int = 256, dim: int = 512):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(hidden, dim, kernel_size=5, stride=2, padding=2)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = F.gelu(self.conv3(x))
        return self.norm(x.transpose(1, 2))


class FlexBlock(nn.Module):
    """Pre-norm block with the parameter names of nn.TransformerEncoderLayer."""

    def __init__(self, dim: int, heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(dim, dim * ff_mult)
        self.linear2 = nn.Linear(dim * ff_mult, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, block_mask) -> torch.Tensor:
        h = self.norm1(x)
        w = self.self_attn.in_proj_weight
        b = self.self_attn.in_proj_bias
        qkv = F.linear(h, w, b)
        q, k, v = qkv.chunk(3, dim=-1)
        bsz, seq, dim = q.shape
        heads = self.self_attn.num_heads
        dh = dim // heads
        q = q.view(bsz, seq, heads, dh).transpose(1, 2).contiguous()
        k = k.view(bsz, seq, heads, dh).transpose(1, 2).contiguous()
        v = v.view(bsz, seq, heads, dh).transpose(1, 2).contiguous()
        a = _flex_attn(q, k, v, block_mask=block_mask)
        a = a.transpose(1, 2).reshape(bsz, seq, dim)
        a = self.self_attn.out_proj(a)
        x = x + self.dropout1(a)
        h = self.norm2(x)
        x = x + self.dropout2(self.linear2(self.dropout(F.gelu(self.linear1(h)))))
        return x


def _block_mask(kind: str, bsz: int, heads: int, total: int,
                valid_len: torch.Tensor, device, window: int = 128,
                gstart: int | None = None, n_global: int = 0,
                feedback: bool = True):
    if create_block_mask is None:
        raise RuntimeError(f"FlexAttention unavailable: {_FLEX_IMPORT_ERROR}")
    total = int(total)
    window = int(window)
    gstart = None if gstart is None else int(gstart)
    n_global = int(n_global)
    feedback = bool(feedback)

    def mod(b, h, q, k):
        n = valid_len[b]
        cq = q < n
        ck = k < n
        if kind == "full":
            return cq & ck
        out = cq & ck & ((q - k).abs() <= window)
        if gstart is not None:
            gq = (q >= gstart) & (q < gstart + n_global)
            gk = (k >= gstart) & (k < gstart + n_global)
            if feedback:
                out = out | (cq & gk)
            out = out | (gq & ck) | (gq & gk)
        return out

    if torch.device(device).type == "cuda" and os.environ.get("DCR_COMPILE_BLOCK_MASK", "1") == "1":
        global _COMPILED_CBM
        if _COMPILED_CBM is None:
            _COMPILED_CBM = torch.compile(create_block_mask, dynamic=True)
        return _COMPILED_CBM(mod, bsz, heads, total, total, device, 128)
    return create_block_mask(mod, B=bsz, H=heads, Q_LEN=total, KV_LEN=total,
                             device=device, BLOCK_SIZE=128)


class FullChartModel(nn.Module):
    def __init__(self, dim: int = 256, layers: int = 8, heads: int = 8,
                 ff_mult: int = 4, dropout: float = 0.1,
                 in_channels: int = 20, conv_hidden: int = 256,
                 max_frames: int = 22000, local_layers: int = 0,
                 window: int = 128, upper_window: int | None = None,
                 global_tokens: int = 0, global_feedback: bool = True):
        super().__init__()
        self.dim = int(dim)
        self.layers = int(layers)
        self.heads = int(heads)
        self.local_layers = max(0, min(int(local_layers), self.layers))
        self.window = int(window)
        # Blocks at index >= local_layers use this radius.  None means
        # "same as window", which reproduces the original single-window model.
        self.upper_window = (self.window if upper_window is None
                             or int(upper_window) <= 0 else int(upper_window))
        self.global_tokens = int(global_tokens)
        self.global_feedback = bool(global_feedback)
        self.mode = "sparse" if self.global_tokens > 0 or self.local_layers > 0 else "dense"

        self.conv = ConvStem(int(in_channels), int(conv_hidden), self.dim)
        self.pos = SinusoidalPE(self.dim, int(max_frames))
        self.mask_emb = nn.Parameter(torch.randn(self.dim) * 0.02)
        self.student_head = nn.Linear(self.dim, self.dim)

        self.blocks = nn.ModuleList([
            FlexBlock(self.dim, self.heads, int(ff_mult), float(dropout))
            for _ in range(self.layers)
        ])
        self.norm = nn.LayerNorm(self.dim)

        self.teacher_blocks = copy.deepcopy(self.blocks)
        self.teacher_norm = copy.deepcopy(self.norm)
        for p in self.teacher_blocks.parameters():
            p.requires_grad_(False)
        for p in self.teacher_norm.parameters():
            p.requires_grad_(False)

        if self.global_tokens > 0:
            self.student_globals = nn.Parameter(
                torch.randn(1, self.global_tokens, self.dim) * 0.02)
            self.teacher_globals = nn.Parameter(
                self.student_globals.detach().clone())
            self.teacher_globals.requires_grad_(False)
        else:
            self.register_parameter("student_globals", None)
            self.register_parameter("teacher_globals", None)

    def set_upper_window(self, value: int | None):
        """Switch the radius of blocks >= local_layers at inference time."""
        self.upper_window = (self.window if value is None or int(value) <= 0
                             else int(value))
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher_blocks.eval()
        self.teacher_norm.eval()
        return self

    def _features(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        f = self.conv(x)
        if mask is not None:
            f = torch.where(mask.unsqueeze(-1), self.mask_emb, f)
        return self.pos(f)

    def _run(self, f: torch.Tensor, valid_len: torch.Tensor,
             blocks: nn.ModuleList, norm: nn.Module,
             globals_: torch.Tensor | None, return_layers: bool = False):
        bsz, total, _ = f.shape
        layers = []
        if self.mode == "dense":
            bm = _block_mask("full", bsz, self.heads, total, valid_len,
                             f.device, window=self.window)
            for blk in blocks:
                f = blk(f, bm)
                if return_layers:
                    layers.append(f)
            return norm(f), None, layers

        local_bm = _block_mask("local", bsz, self.heads, total, valid_len,
                               f.device, window=self.window)
        # Mask for the upper half of the stack; it keeps the global positions
        # but uses the wider radius.  Without global tokens it is simply the
        # wider local band.
        upper_bm = None
        if self.global_tokens > 0:
            upper_bm = _block_mask("local", bsz, self.heads,
                                   total + self.global_tokens, valid_len,
                                   f.device, window=self.upper_window,
                                   gstart=total, n_global=self.global_tokens,
                                   feedback=self.global_feedback)
        elif self.local_layers < self.layers:
            upper_bm = _block_mask("local", bsz, self.heads, total, valid_len,
                                   f.device, window=self.upper_window)
        for i, blk in enumerate(blocks):
            if i == self.local_layers and self.global_tokens > 0:
                g = globals_.expand(bsz, -1, -1)
                f = torch.cat([f, g], dim=1)
            bm = local_bm if i < self.local_layers else upper_bm
            f = blk(f, bm)
            if return_layers:
                layers.append(f[:, :total])
        out = norm(f)
        glob = out[:, total:] if self.global_tokens > 0 else None
        return out[:, :total], glob, layers

    def forward_student(self, x: torch.Tensor, valid_len: torch.Tensor,
                        mask: torch.Tensor | None = None,
                        return_layers: bool = False):
        f = self._features(x, mask)
        return self._run(f, valid_len, self.blocks, self.norm,
                         self.student_globals, return_layers=return_layers)

    @torch.no_grad()
    def forward_teacher(self, x: torch.Tensor, valid_len: torch.Tensor,
                        return_layers: bool = True):
        f = self._features(x, None)
        _, _, layers = self._run(f, valid_len, self.teacher_blocks, self.teacher_norm,
                                 self.teacher_globals, return_layers=return_layers)
        return layers

    def target(self, layers, mask: torch.Tensor, top_k: int = 6):
        k = min(int(top_k), len(layers))
        ys = [F.layer_norm(layer, (self.dim,)) for layer in layers[-k:]]
        y = torch.stack(ys, dim=0).mean(dim=0)
        return y[mask]

    def predict(self, out: torch.Tensor, mask: torch.Tensor):
        return self.student_head(out[mask])

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_count(self) -> dict:
        def n(m):
            return sum(p.numel() for p in m.parameters())
        return {
            "conv": n(self.conv),
            "student_blocks": n(self.blocks),
            "student_norm": n(self.norm),
            "student_globals": 0 if self.student_globals is None else self.student_globals.numel(),
            "head": n(self.student_head),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }


class EMAState:
    """FP32 master copy of the teacher (same convention as d2v_main.model)."""

    def __init__(self, teacher_params, enabled: bool = True):
        self.enabled = bool(enabled)
        self.device = teacher_params[0].device if teacher_params else torch.device("cpu")
        self.master = ([p.detach().float().clone() for p in teacher_params]
                       if self.enabled else None)

    @torch.no_grad()
    def update(self, teacher_params, student_params, decay: float):
        if self.enabled:
            for m, t, s in zip(self.master, teacher_params, student_params):
                m.mul_(decay).add_(s.detach().float(), alpha=1.0 - decay)
                t.copy_(m)
        else:
            for t, s in zip(teacher_params, student_params):
                t.mul_(decay).add_(s.detach(), alpha=1.0 - decay)

    def state_dict(self):
        return {"enabled": self.enabled, "master": self.master}

    def load_state_dict(self, state):
        if not state:
            return
        self.enabled = bool(state.get("enabled", self.enabled))
        master = state.get("master")
        if master is not None:
            self.master = [m.detach().float().to(self.device) for m in master]
