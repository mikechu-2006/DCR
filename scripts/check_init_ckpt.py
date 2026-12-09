#!/usr/bin/env python3
"""Pre-flight check for a continuation stage.

Loads the init checkpoint strictly into the arm's architecture (so a position
table or channel change is caught before a long run), then optionally runs one
student/teacher forward+backward at the longest planned sequence length to record
peak memory and step time.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.config import load_config  # noqa: E402
from d2v_main.masking import span_mask  # noqa: E402
from dcr.full_chart_encoder import FullChartModel  # noqa: E402
from pretrain_full_chart_radius import ARMS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--arm", default="s512l")
    ap.add_argument("--upper-window", type=int, default=512)
    ap.add_argument("--config", type=Path,
                    default=ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    ap.add_argument("--max-frames", type=int, default=24000)
    ap.add_argument("--forward", action="store_true")
    ap.add_argument("--tokens", type=int, default=23334, help="tokens for --forward")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--steps", type=int, default=1,
                    help="repeat the fwd/bwd this many times; step 1 includes compile")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config(args.config)
    spec = ChannelSpec.from_config(cfg)
    pm = ARMS[args.arm]
    model = FullChartModel(
        dim=pm["dim"], layers=pm["layers"], heads=pm["heads"],
        ff_mult=pm["ff_mult"], dropout=0.1, in_channels=spec.n_channels,
        conv_hidden=pm["conv_hidden"], max_frames=int(args.max_frames),
        local_layers=pm["local_layers"], window=128,
        upper_window=args.upper_window, global_tokens=pm["global_tokens"],
        global_feedback=pm["global_feedback"])
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state, strict=True)
    print(f"[init] loaded {args.ckpt} strictly: epoch={ck.get('epoch')} "
          f"step={ck.get('step')} tensors={len(state)} "
          f"params={model.parameter_count()}", flush=True)
    print(f"[init] in_channels={spec.n_channels} max_frames={args.max_frames} "
          f"upper_window={args.upper_window} channels={spec.n_channels}", flush=True)
    if not args.forward:
        return 0

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = model.to(device).train()
    n = int(args.tokens)
    x = torch.zeros(args.batch, spec.n_channels, 2 * n, device=device)
    x[:, :4, :] = torch.rand(args.batch, 4, 2 * n, device=device)
    valid = torch.full((args.batch,), n, dtype=torch.long, device=device)
    gen = torch.Generator().manual_seed(0)
    m = span_mask(valid.cpu(), n, 0.065, 10, generator=gen).to(device)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=3e-5)
    times = []
    for step in range(max(1, args.steps)):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast(device_type=device.type,
                            dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out, _, _ = model.forward_student(x, valid, m)
            tlayers = model.forward_teacher(x, valid)
            target = model.target(tlayers, m, top_k=6)
            pred = model.predict(out, m)
            loss = F.smooth_l1_loss(pred.float(), target.float(), beta=1.0)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        times.append(dt)
        peak = (torch.cuda.max_memory_allocated() / 2**30) if device.type == "cuda" else 0.0
        print(f"[init] step={step} tokens={args.batch * n} secs={dt:.2f} "
              f"peak_gib={peak:.2f} loss={float(loss.detach()):.5f} "
              f"masked={int(m.sum())} split={float(m.sum()) / max(1, args.batch * n):.3f}")
    steady = times[1:] or times
    tok_s = args.batch * n / (sum(steady) / len(steady))
    print(f"[init] steady_secs={sum(steady) / len(steady):.2f} "
          f"tokens_per_s={tok_s:.0f} "
          f"hours_for_813239866={813239866 / tok_s / 3600:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
