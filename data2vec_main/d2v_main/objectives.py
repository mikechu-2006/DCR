"""Masked-frame utilities for the a20d pretraining-objective ablation.

Both arms (RECON and D2V) must see exactly the same student input.  The frames
belonging to a masked 50 Hz token (frames 2j, 2j+1) are zeroed *before* the
convolution, and the conv output at the masked tokens is replaced by mask_emb
afterwards.  With a convolutional stem, post-conv masking alone leaves the
reconstruction target inside the receptive field of the neighbouring tokens.

RECON predicts the two normalised raw frames of each masked token (40 values);
D2V predicts the EMA teacher's top-6 LayerNorm-averaged representation (512).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def frame_mask_from_tokens(mask: torch.Tensor, n_frames: int) -> torch.Tensor:
    """(B, tok) token mask -> (B, n_frames) frame mask (token j -> 2j, 2j+1)."""
    b, tok = mask.shape
    fm = torch.zeros((b, 2 * tok), dtype=torch.bool, device=mask.device)
    fm[:, 0::2] = mask
    fm[:, 1::2] = mask
    return fm[:, :n_frames]


def frame_valid_mask(valid_len: torch.Tensor, n_frames: int) -> torch.Tensor:
    """(B,) valid frame counts -> (B, n_frames) bool."""
    return torch.arange(n_frames, device=valid_len.device)[None, :] < valid_len[:, None]


def zero_masked_frames(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return a copy of x whose masked-token frames are zero in every channel."""
    fm = frame_mask_from_tokens(mask, x.size(-1))
    return x.masked_fill(fm.unsqueeze(1), 0.0)


def pair_targets(x: torch.Tensor, mask: torch.Tensor, frame_valid: torch.Tensor,
                 mean: torch.Tensor, std: torch.Tensor):
    """Normalised (x-mean)/std targets for the masked tokens.

    x: (B, C, T) raw 100 Hz frames; mask: (B, tok); frame_valid: (B, T).
    mean/std: (C,) or broadcastable.  Returns target (N, 2, C) fp32 and the
    per-frame validity weight (N, 2) so a half-valid trailing token only
    contributes its real frame.
    """
    b, c, t = x.shape
    tok = mask.size(1)
    mu = mean.float().reshape(1, -1, 1) if mean.dim() == 1 else mean.float()
    sd = std.float().reshape(1, -1, 1) if std.dim() == 1 else std.float()
    xn = (x.float() - mu) / sd
    xf = xn.permute(0, 2, 1)  # (B, T, C)
    vf = frame_valid
    if t < 2 * tok:           # only the last token can be half valid
        xf = F.pad(xf, (0, 0, 0, 1))
        vf = F.pad(vf, (0, 0), value=False)
    xf = xf[:, : 2 * tok].reshape(b, tok, 2, c)
    vf = vf[:, : 2 * tok].reshape(b, tok, 2)
    return xf[mask], vf[mask].float()


def recon_loss(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor,
               beta: float = 1.0) -> torch.Tensor:
    """FP32 Smooth-L1 over valid target frames; pred/target are (N, 2, C)."""
    loss = F.smooth_l1_loss(pred.float(), target.float(), beta=beta, reduction="none")
    w = weight.unsqueeze(-1)
    denom = (w.sum() * pred.size(-1)).clamp_min(1.0)
    return (loss * w).sum() / denom
