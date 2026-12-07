"""Feature and inference contract for the H4c s1 D_ext5 deployment."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from .h4c_heads import CHECKPOINT, CHECKPOINT_SHA, EXT5_CHECKPOINT_SHA, ROOT

D_CONTRACT = "h4c-s1-d-1m-ext5-v1"
CM_CONTRACT = "h4c-s1-cm3p-ext-v1"


def external_features(text, overall, sunny, hit_length=None):
    """Use API hit_length when available, otherwise estimate active seconds from .osu."""
    import math
    import re

    section = None
    notes = []
    breaks = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line
        elif line and not line.startswith("//"):
            if section == "[HitObjects]":
                notes.append(int(line.split(",", 3)[2]))
            elif section == "[Events]" and line.startswith(("2,", "Break,")):
                _, start, end, *_ = line.split(",")
                breaks.append((int(start), int(end)))
    od = re.search(r"^OverallDifficulty:\s*([\d.]+)\s*$", text, re.M)
    if not notes or not od:
        raise ValueError("Chart has no hit objects or OverallDifficulty")
    if hit_length is None:
        start, end = min(notes), max(notes)
        # Clip break intervals to the hit-object span, taking their union.
        active_ms = end - start
        for left, right in sorted(breaks):
            left, right = max(start, left), min(end, right)
            if right > left:
                active_ms -= right - left
                start = right
        hit_length = max(1, active_ms // 1000)
    return [overall, sunny, math.log1p(len(notes)), float(od[1]), math.log(hit_length)]


def apply_head(head, features, *, float32=False):
    import numpy as np

    values = (np.asarray(features, dtype=np.float64) - head["mu"]) / head["sd"]
    if float32:
        return values.astype(np.float32) @ np.asarray(head["w"], dtype=np.float32)
    return values @ head["w"]


def score_d(checkpoint, paths, device_name, batch_size, *, head_output=None):
    import torch
    from scripts import step2_chart_encoder as encoder

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Full P4 s1 D checkpoint missing: {checkpoint}")
    if encoder.sha256_file(checkpoint) not in (CHECKPOINT_SHA, EXT5_CHECKPOINT_SHA):
        raise ValueError("D checkpoint does not match Full P4 s1 D at 1M views")
    encoder.set_deterministic(0)
    device = encoder.resolve_device(device_name)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    options = state["args"]
    config = encoder.resolve_cfg(SimpleNamespace(
        config=str(ROOT / "data2vec_main/configs/audio_style_a20.yaml"),
        window_sec=options["window_sec"], frame_hz=options["frame_hz"], sigma_ms=options["sigma_ms"]),
        state)
    spec = encoder.ChannelSpec.from_config(config)
    model = encoder.Data2VecModel(config)
    encoder.load_model_state_expanded(model, state, expand=False)
    head = encoder.ChartHead(config["model"]["dim"], options["hid"], options["dropout"])
    head.load_state_dict(state["head"], strict=True)
    if head_output is not None:
        torch.save(state["head"], head_output)
    del state
    model.to(device).eval()
    head.to(device).eval()
    cache = encoder.ChartCache(SimpleNamespace(path=paths.__getitem__), options["frame_hz"],
                               round(options["window_sec"] * options["frame_hz"]),
                               options["sigma_ms"], round(options["min_valid_sec"] * options["frame_hz"]), spec)
    result = {}
    ids = sorted(paths)
    for offset in range(0, len(ids), batch_size):
        result.update(encoder.encode_charts(model, head, cache, ids[offset:offset+batch_size],
                                             SimpleNamespace(max_windows=24), device, batch_charts=batch_size))
        cache._cache.clear()
        cache._attr_cache.clear()
        done = len(result)
        if len(ids) > 1 and (done == len(ids) or done // 10 != offset // 10):
            print(f"[D inference] {done}/{len(ids)} charts scored", flush=True)
    return result


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--chart", required=True, type=Path)
    args = parser.parse_args()
    result = score_d(args.checkpoint, {1: args.chart}, "cpu", 1)
    print(json.dumps({"d": result[1]}))


if __name__ == "__main__":
    main()
