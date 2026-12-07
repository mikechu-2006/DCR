"""Export the frozen H4c D student and rank head for ONNX Runtime Web validation."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from .h4c_heads import CHECKPOINT, CHECKPOINT_SHA, EXT5_CHECKPOINT_SHA, HEADS, ROOT


class WindowEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.conv = model.conv
        self.pos = model.pos
        self.student = model.student

    def forward(self, chart_window, valid_frames):
        token_count = (chart_window.shape[-1] + 1) // 2
        valid_tokens = (valid_frames + 1) // 2
        mask = torch.arange(token_count, device=chart_window.device)[None, :] < valid_tokens[:, None]
        tokens, _ = self.student(self.pos(self.conv(chart_window)), key_padding_mask=~mask)
        tokens = torch.nan_to_num(tokens, nan=0.0, posinf=1e4, neginf=-1e4)
        return (tokens * mask.unsqueeze(-1)).sum(dim=1) / valid_tokens.clamp_min(1).unsqueeze(-1)


class Int8Weight(nn.Module):
    """Store signed 8-bit weights with one scale per output channel."""
    def __init__(self, weight):
        super().__init__()
        axes = tuple(range(1, weight.ndim))
        scale = weight.detach().abs().amax(dim=axes, keepdim=True).clamp_min(1e-12) / 127
        self.register_buffer("scale", scale)
        self.register_buffer("weight", (weight.detach() / scale).round().clamp(-127, 127).to(torch.int8))

    def forward(self, _original):
        return self.weight.float() * self.scale


def quantize_weights(model):
    for module in list(model.modules()):
        for name, param in list(module.named_parameters(recurse=False)):
            if param.ndim >= 2:
                nn.utils.parametrize.register_parametrization(module, name, Int8Weight(param))


def write_onnx(module, args, dest, inputs, outputs):
    # The legacy exporter emits the graph in libtorch. Its optional Python ONNX
    # pass inserts custom-domain functions only. These models use standard ops.
    from importlib.util import find_spec
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

    custom_functions = nullcontext() if find_spec("onnx") else patch.object(
        onnx_proto_utils, "_add_onnxscript_fn", side_effect=lambda graph, _opsets: graph)
    with custom_functions, torch.no_grad():
        torch.onnx.export(module, args, str(dest), input_names=inputs, output_names=outputs,
                          dynamo=False, opset_version=17, do_constant_folding=False)


def export_d(checkpoint, out, chart):
    from scripts import step2_chart_encoder as encoder

    checkpoint_sha = encoder.sha256_file(checkpoint)
    if checkpoint_sha not in (CHECKPOINT_SHA, EXT5_CHECKPOINT_SHA):
        raise ValueError("Unexpected Full P4 s1 D checkpoint")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    args = SimpleNamespace(**state["args"])
    args.config = str(ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    config = encoder.resolve_cfg(args, state)
    model = encoder.Data2VecModel(config)
    encoder.load_model_state_expanded(model, state, expand=False)
    rank_head = encoder.ChartHead(config["model"]["dim"], args.hid, args.dropout)
    rank_head.load_state_dict(state["head"], strict=True)
    del state
    window_model = WindowEncoder(model).eval()
    del model
    rank_head.eval()
    torch.backends.mha.set_fastpath_enabled(False)
    frames = round(args.window_sec * args.frame_hz)
    spec = encoder.ChannelSpec.from_config(config)
    chart_cache = encoder.ChartCache(SimpleNamespace(path=lambda _: chart), args.frame_hz, frames,
                                     args.sigma_ms, round(args.min_valid_sec * args.frame_hz), spec)
    _, chart_frames = chart_cache.get(1)
    starts = encoder.window_starts(chart_frames, frames)[:24]
    if not starts:
        raise ValueError("Fixture does not contain a playable chart")
    windows, valid = chart_cache.build(1, starts)
    windows, valid = torch.from_numpy(windows), torch.from_numpy(valid)
    with torch.no_grad():
        reference = torch.cat([window_model(w[None], v[None]) for w, v in zip(windows, valid)])
        weights = ((valid + 1) // 2).float()[:, None]
        pooled = torch.nn.functional.normalize((reference * weights).sum(0)[None], dim=-1)
        ref_d = rank_head(pooled).item()
    quantize_weights(window_model)
    out.mkdir(parents=True, exist_ok=True)
    write_onnx(window_model, (windows[:1], valid[:1]), out / "d-window-int8.onnx",
               ["chart_window", "valid_frames"], ["window_vector"])
    write_onnx(rank_head, (pooled,), out / "d-rank.onnx", ["chart_vector"], ["d"])
    windows.numpy().astype("<f4").tofile(out / "fixture-windows.f32")
    valid.numpy().astype("<i4").tofile(out / "fixture-valid.i32")
    np.asarray([ref_d], dtype="<f4").tofile(out / "fixture-d.f32")
    (out / "d-browser.json").write_text(json.dumps({
        "checkpoint": checkpoint_sha, "contract": "h4c-d-int8-mina0723-v1",
        "models": {key: {"path": name, "sha256": encoder.sha256_file(out / name)}
                   for key, name in (("window", "d-window-int8.onnx"), ("rank", "d-rank.onnx"))},
    }) + "\n")
    print(f"Exported D inference and one reference chart to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, default=HEADS.parent / "mma_browser_models")
    parser.add_argument("--chart", type=Path, default=ROOT / "data/osu_cache/1113737.osu")
    args = parser.parse_args()
    export_d(args.checkpoint, args.out, args.chart)


if __name__ == "__main__":
    main()
