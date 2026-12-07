#!/usr/bin/env python
"""Block-mask smoke: verify eager create_block_mask path on torch 2.5.1 CUDA.

The new HPC env (torch 2.5.1+cu124) cannot trace the torch.compile'd
create_block_mask (vmap .item() error).  The seed-0 environment used torch
2.11+cu128.  This script measures forward/backward with the eager block-mask
fallback (DCR_COMPILE_BLOCK_MASK=0) on realistic 21k-token segments.
"""
import os, sys, time
# Exercise the default (compiled) paths on the torch 2.11 venv.
print("[smoke] env DCR_COMPILE_BLOCK_MASK=", os.environ.get("DCR_COMPILE_BLOCK_MASK"),
      "DCR_FLEX_COMPILE=", os.environ.get("DCR_FLEX_COMPILE"))
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data2vec_main"))
import torch
from d2v_main.config import load_config
from d2v_main.attributes import ChannelSpec
from dcr.full_chart_encoder import FullChartModel, _block_mask

cfg = load_config(ROOT / "data2vec_main/configs/audio_style_a20.yaml")
spec = ChannelSpec.from_config(cfg)
print("[smoke] torch", torch.__version__, "cuda", torch.cuda.get_device_name(0))


def make(upper, T=21000, B=2):
    m = FullChartModel(dim=512, layers=8, heads=8, ff_mult=4, dropout=0.1,
                       in_channels=spec.n_channels, conv_hidden=256, max_frames=23000,
                       local_layers=4, window=128, upper_window=upper,
                       global_tokens=32, global_feedback=False).cuda().train()
    x = (torch.randn(B, spec.n_channels, 2 * T, device="cuda") * 0.1)
    valid = torch.tensor([T, 19000], device="cuda")
    mask = torch.zeros(B, T, dtype=torch.bool, device="cuda")
    mask[:, 100:200] = True
    mask[1, 5000:5100] = True
    return m, x, valid, mask


for upper in (128, 512):
    m, x, valid, mask = make(upper)
    torch.cuda.reset_peak_memory_stats()
    # warmup + timing
    for it in range(3):
        t0 = time.time()
        out, _, _ = m.forward_student(x, valid, mask)
        loss = out.float().mean()
        loss.backward()
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"[smoke] upper={upper} iter={it} fwd+bwd={dt:.3f}s "
              f"peak_mem={torch.cuda.max_memory_allocated()/2**30:.1f}GiB")
    m.zero_grad(set_to_none=True)
    del m, x, valid, mask
    torch.cuda.empty_cache()
print("[smoke] OK")
