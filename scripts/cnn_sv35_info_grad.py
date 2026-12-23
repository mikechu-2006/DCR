"""E1: local input sensitivity at aligned interior tokens of frozen H60 backbones.

Each chart contributes one 50 Hz onset. Gradients are with respect to the 12
continuous note channels on the 100 Hz raster, not derivatives of discrete note
events. For a hidden vector, Gaussian projections estimate the column norms of
its input Jacobian up to a constant. All rows are normalized before averaging.
"""
from __future__ import annotations

import numpy as np
import torch

from dcr.cnn_history_train import groups


SEED = 20261222
PROJECTIONS = 4
# Max support in 100 Hz frames. Stem adds 6, conv blocks add 2*d, MHA adds 2742.
RADII = dict(h0=6, h2=12, h4=36, h6=132, hA=2874, h9=2888, h12=3000, r=3000)
R = RADII["r"]
MARGIN = R + 100
LAG = np.arange(-R, R + 1) * 10
EDGES = (0, 20, 40, 80, 160, 320, 640, 1280, 1320, 2580, 8000, 30000)


def _choose(p, length, bid):
    candidates = np.flatnonzero(p > 0)
    safe = candidates[(2*candidates >= MARGIN) & (2*candidates+MARGIN < length)]
    if not len(safe):
        return None
    rng = np.random.default_rng([SEED, bid, 0])
    return int(rng.choice(safe))


def _describe(profile):
    """Summarize an equal-chart mean profile. Bands exclude the center."""
    if not np.isclose(profile.sum(), 1) or (profile < 0).any():
        raise ValueError("Invalid gradient distribution")
    cdf = np.cumsum(np.bincount(abs(LAG)//10, weights=profile))
    bands = {f"{a}-{b}": float(profile[(abs(LAG)>a) & (abs(LAG)<=b)].sum())
             for a, b in zip(EDGES, EDGES[1:])}
    return dict(past=float(profile[:R].sum()), center=float(profile[R]),
                future=float(profile[R+1:].sum()), bands=bands,
                peak_ms=int(LAG[profile.argmax()]),
                **{f"q{q}_ms": int(cdf.searchsorted(q/100))*10 for q in (50, 90, 95, 99)})


def _profile(grad, centers, radius):
    """Check the entire padded chart, then keep aligned ±30 s for plotting."""
    lag = torch.arange(grad.size(1), device=grad.device)[None, :] - centers[:, None]
    if not torch.isfinite(grad).all() or grad.masked_fill(lag.abs() <= radius, 0).any():
        raise ValueError(f"Nonfinite gradient or nonzero outside ±{radius*10} ms")
    index = centers[:, None] + torch.arange(-R, R+1, device=grad.device)[None, :]
    raw = grad.gather(1, index).cpu().numpy().astype(np.float64)
    totals = raw.sum(1, keepdims=True)
    if not (totals > 0).all():
        raise ValueError("Cannot normalize a zero gradient")
    return raw / totals


def _batch(net, tensors, ids, tokens, device):
    x, od, p, lengths = (v.to(device) for v in tensors)
    x = x.float().requires_grad_(True)
    t = torch.tensor(tokens, device=device)
    rows = torch.arange(len(ids), device=device)
    local = net.local
    stages = dict(h0=local.norm, h2=local.blocks[1], h4=local.blocks[3],
                  h6=local.blocks[5], hA=net.attention, h9=local.blocks[8],
                  h12=local.blocks[11])
    vectors = {}

    def capture(key):
        def hook(_module, _args, out):
            vectors[key] = out[rows, t].float()
        return hook

    hooks = [module.register_forward_hook(capture(key)) for key, module in stages.items()]
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            _, info = net(x, od, p, lengths, return_details=True)
        vectors["r"] = info["r"][rows, t].float()
    finally:
        for handle in hooks:
            handle.remove()
    # Identical per-chart directions for every layer, model and seed.
    noise = np.stack([np.random.default_rng([SEED, i, 1]).standard_normal((PROJECTIONS, 96))
                      for i in ids], axis=1)
    probes = torch.as_tensor(noise, device=device, dtype=torch.float32)
    profiles = {}
    for key, radius in RADII.items():
        v = vectors[key]
        scores = [v.sum()] if key == "r" else [(v*z).sum() for z in probes]
        mass = torch.zeros_like(x[:, 0])
        # Multi-chart batches are independent. Each pass gives one VJP per chart.
        for score in scores:
            grad, = torch.autograd.grad(score, x, retain_graph=key != "r")
            mass.add_(grad[:, :12].abs().sum(1))
        profiles[key] = _profile(mass, 2*t, radius)
    return profiles


@torch.inference_mode(False)
@torch.enable_grad()
def measure(net, inputs, ids, device):
    """Return JSON-compatible summary and NPZ-ready signed-lag gradient curves."""
    device = torch.device(device)
    ids = list(map(int, ids))
    if (not ids or len(ids) != len(set(ids)) or net.training or net.field != 6001
            or net.attention.use_raw or tuple(net.dilations) != (1, 2, 4, 8, 16, 32)*2):
        raise ValueError("Expected distinct chart IDs and eval-mode H60 or A2-160")
    kept, points, dropped = [], [], []
    parts = {k: [] for k in RADII}
    for group in groups(ids, inputs.frames, 96000 if device.type == "cuda" else 16000):
        batch = inputs.batch(group)
        positions = [_choose(p.numpy(), int(length), bid)
                     for bid, p, length in zip(group, batch[2], batch[3], strict=True)]
        valid = [j for j, t in enumerate(positions) if t is not None]
        if len(valid) != len(group):
            dropped.extend(i for i, t in zip(group, positions, strict=True) if t is None)
            if not valid:
                continue
            group = [group[j] for j in valid]
            positions = [positions[j] for j in valid]
            batch = tuple(arr[valid] for arr in batch)
        kept.extend(group)
        points.extend(positions)
        result = _batch(net, batch, group, positions, device)
        for k, value in result.items():
            parts[k].append(value)
    if not kept:
        raise ValueError("No interior onset at least 31 s from both chart edges")
    curves = dict(lag_ms=LAG, ids=np.asarray(kept), tokens=np.asarray(points))
    layers = {}
    for k, chunks in parts.items():
        rows = np.concatenate(chunks)
        profile = rows.mean(0)
        curves[k] = profile
        curves[k+"_rows"] = rows.astype(np.float32)
        layers[k] = dict(_describe(profile), max_radius_ms=10*RADII[k])
    summary = dict(n=len(kept), dropped=dropped, margin_ms=10*MARGIN, seed=SEED,
                   projections=PROJECTIONS, bands_ms="(left, right] both sides, center separate",
                   lag_origin="100 Hz frame 2*t of sampled 50 Hz onset token",
                   normalization="sum absolute gradients over projections and 12 input channels, normalize per chart, then average charts",
                   precision="bf16-autocast" if device.type == "cuda" else "fp32", layers=layers)
    return summary, curves
