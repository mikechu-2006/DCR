#!/usr/bin/env python
"""Self-checks for the attribute-channel behaviour trainer (E1/E3 plan §4).

Covers the data-layer contract that has to stay identical between pretraining
(d2v_main/data.py), behaviour training (ChartCache), in-training export and
score-only:

  1. 8/19/20-channel windows are the base piano roll concatenated with
     build_attribute_window, element for element, at the same starts;
  2. tail/padded windows keep the correct valid length and channel count;
  3. resolve_cfg prefers the checkpoint cfg, rejects an inconsistent channel
     layout, and falls back to the YAML for legacy checkpoints.

Run: python scripts/test_chart_encoder_channels.py
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))

from d2v_main.attributes import (  # noqa: E402
    ChannelSpec, build_attribute_window, parse_attributes,
)
from d2v_main.charts import ChartStore, build_window, parse_chart  # noqa: E402
from scripts.step2_chart_encoder import ChartCache, resolve_cfg  # noqa: E402

CHECKS = []
# Charts used by data2vec_main/scripts/smoke_test.py (4K mania, real timing points).
CHARTS = [193127, 193128, 193129]


def check(name: str, cond: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def attr_spec(groups: dict, in_channels: int) -> ChannelSpec:
    return ChannelSpec.from_config({"data": {"channels": {
        "version": "attr_v1", "groups": groups}}})


GROUPS_19 = {"release": {}, "tempo": {"bpm": True, "beat_phase": "sin_cos",
                                      "bar_phase": "sin_cos"},
             "sv": {"level": True, "change_pulse": True}}
GROUPS_20 = dict(GROUPS_19, kiai={})


class FakeArgs:
    def __init__(self, config: str):
        self.config = config
        self.window_sec = 16.0
        self.frame_hz = 100
        self.sigma_ms = 8.0


def main() -> int:
    osu_dir = ROOT / "data/osu_cache"
    if not osu_dir.exists():
        print("SKIP: data/osu_cache not present")
        return 0
    store = ChartStore(osu_dir, ids=CHARTS)
    if len(store) < len(CHARTS):
        print("SKIP: smoke charts not in data/osu_cache")
        return 0
    cid = CHARTS[0]
    events, n_frames = parse_chart(str(store.path(cid)), 100)
    attrs = parse_attributes(str(store.path(cid)), 100)
    check("chart parses with timing attributes", n_frames > 1600 and len(events) > 0,
          f"n_frames={n_frames} events={len(events)}")

    starts = [0, 800, 1600, max(0, n_frames - 800), max(0, n_frames - 400)]
    win_frames = 1600
    base_cache = ChartCache(store, 100, win_frames, 8.0, 100, spec=ChannelSpec.base())
    base, valid = base_cache.build(cid, starts)
    check("8ch window shape", base.shape == (len(starts), 8, win_frames), str(base.shape))
    expected_valid = [max(0, min(win_frames, n_frames - s)) for s in starts]
    check("valid lengths clamp at chart end", valid.tolist() == expected_valid,
          f"{valid.tolist()}")

    for name, groups, n_ch in (("a19", GROUPS_19, 19), ("a20", GROUPS_20, 20)):
        spec = attr_spec(groups, n_ch)
        check(f"{name} spec channel count", spec.n_channels == n_ch, str(spec.n_channels))
        cache = ChartCache(store, 100, win_frames, 8.0, 100, spec=spec)
        got, got_valid = cache.build(cid, starts)
        check(f"{name} window shape", got.shape == (len(starts), n_ch, win_frames),
              str(got.shape))
        check(f"{name} valid lengths match 8ch", np.array_equal(got_valid, valid))
        ok = True
        for i, s in enumerate(starts):
            s = max(0, int(s))
            ref = build_window(events, s, win_frames, 100, 8.0)
            ref = np.concatenate(
                [ref, build_attribute_window(attrs, s, win_frames, 100, spec, 8.0)],
                axis=0)
            if not np.array_equal(got[i], ref):
                ok = False
                break
        check(f"{name} window == base8 + attribute block", ok)
        # A partial tail window keeps the base 8 channels zero-padded past the
        # valid length; attribute channels may carry chart-level context there
        # (tempo/SV are defined by the last timing point), exactly as in
        # d2v_main/data.py, and the valid mask excludes those frames.
        tail = starts[-1]
        pad_from = max(0, min(win_frames, n_frames - tail))
        check(f"{name} tail base channels zero-padded",
              bool(np.all(got[-1][:8, pad_from:] == 0.0)) if pad_from < win_frames else True,
              f"pad_from={pad_from}")
        check(f"{name} tail valid length", int(got_valid[-1]) == pad_from,
              f"valid={int(got_valid[-1])} expected={pad_from}")

    # ---- cfg resolution: checkpoint cfg wins over the YAML path
    a20_cfg = {"data": {"channels": {"version": "attr_v1", "groups": GROUPS_20},
                        "window_sec": 16.0, "frame_hz": 100,
                        "gaussian_sigma_ms": 8.0},
               "model": {"in_channels": 20, "dim": 512, "layers": 12, "heads": 8,
                         "ff_mult": 4, "conv_hidden": 256, "dropout": 0.1,
                         "top_k": 6, "loss_beta": 1.0, "max_frames": 4096,
                         "mask_prob": 0.065, "mask_length": 10}}
    ckpt = {"cfg": copy.deepcopy(a20_cfg)}
    args = FakeArgs(str(ROOT / "data2vec_main/configs/audio_style_base.yaml"))
    cfg = resolve_cfg(args, ckpt)
    check("resolve_cfg prefers checkpoint cfg", int(cfg["model"]["in_channels"]) == 20)
    check("resolve_cfg keeps attribute channels",
          ChannelSpec.from_config(cfg).n_channels == 20)

    bad = copy.deepcopy(a20_cfg)
    bad["model"]["in_channels"] = 8
    try:
        resolve_cfg(args, {"cfg": bad})
        check("resolve_cfg rejects channel mismatch", False)
    except SystemExit as exc:
        check("resolve_cfg rejects channel mismatch", "channels" in str(exc).lower())

    legacy = {"cfg": {"data": {"frame_hz": 100}, "model": {"in_channels": 8}}}
    try:
        cfg2 = resolve_cfg(FakeArgs(str(ROOT / "data2vec_main/configs/audio_style_base.yaml")),
                           legacy)
        check("legacy 8ch cfg resolves to base spec",
              ChannelSpec.from_config(cfg2).n_channels == 8)
    except Exception as exc:  # noqa: BLE001
        check("legacy 8ch cfg resolves to base spec", False, str(exc))

    # ---- channel expansion helper keeps old columns and zero-inits new ones
    from d2v_main.checkpoint import expand_model_state, infer_in_channels  # noqa: E402
    w = torch.arange(256 * 8 * 5, dtype=torch.float32).reshape(256, 8, 5)
    sd = expand_model_state({"conv.conv1.weight": w}, 20)
    w2 = sd["conv.conv1.weight"]
    check("expand_model_state shape", tuple(w2.shape) == (256, 20, 5), str(tuple(w2.shape)))
    check("expand_model_state keeps old columns", torch.equal(w2[:, :8], w))
    check("expand_model_state zero-inits new columns",
          bool(torch.count_nonzero(w2[:, 8:]) == 0))
    check("infer_in_channels reads conv1", infer_in_channels(sd) == 20)

    ok = all(v for _, v in CHECKS)
    print(f"\n{sum(v for _, v in CHECKS)}/{len(CHECKS)} checks passed")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
