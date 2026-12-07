#!/usr/bin/env python3
"""CPU smoke for the a20d pretraining-objective ablation plumbing.

Checks, without a GPU:
  * pre-conv frame zeroing only touches the masked tokens' frames
  * the student input is invariant to the *values* of the masked frames while
    the RECON target / D2V teacher input change
  * pair_targets handles a half-valid trailing token
  * backbone-only strict loading rejects foreign keys and resets the teacher
  * a 3-step RECON and a 3-step D2V run complete with finite losses
  * resume at step 3 reproduces the continuous run's step-3 loss exactly
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))

from d2v_main.charts import ChartStore, parse_chart  # noqa: E402
from d2v_main.checkpoint import load_backbone_strict  # noqa: E402
from d2v_main.config import dump_config, load_config  # noqa: E402
from d2v_main.model import Data2VecModel  # noqa: E402
from d2v_main.objectives import (frame_mask_from_tokens, pair_targets,  # noqa: E402
                                 recon_loss, zero_masked_frames)
from d2v_main.utils import seed_all  # noqa: E402

FAIL = []


def check(name: str, cond: bool, extra: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + ((" | " + extra) if extra else ""))
    if not cond:
        FAIL.append(name)


def unit_tests() -> None:
    torch.manual_seed(0)
    b, c, t = 2, 20, 16
    x = torch.randn(b, c, t)
    tok = t // 2
    mask = torch.zeros(b, tok, dtype=torch.bool)
    mask[0, 2:5] = True
    mask[1, 7] = True
    fm = frame_mask_from_tokens(mask, t)
    expect = {0: [4, 5, 6, 7, 8, 9], 1: [14, 15]}
    ok = all(sorted(fm[i].nonzero().flatten().tolist()) == expect[i] for i in expect)
    check("frame mask maps token j -> frames 2j,2j+1", ok)
    xs = zero_masked_frames(x, mask)
    keep = (~fm).unsqueeze(1).expand_as(x)
    check("unmasked frames untouched", torch.equal(xs[keep], x[keep]))
    check("masked frames are zero", float(xs[~keep].abs().sum()) == 0.0)
    x2 = x.clone()
    x2[~keep] += 100.0  # perturb only the masked frames
    check("student input invariant to masked values",
          torch.equal(zero_masked_frames(x, mask), zero_masked_frames(x2, mask)))

    mean = torch.zeros(c)
    std = torch.ones(c)
    fv = torch.ones(b, t, dtype=torch.bool)
    fv[1, 15] = False  # half-valid trailing token
    t1, w1 = pair_targets(x, mask, fv, mean, std)
    t2, w2 = pair_targets(x2, mask, fv, mean, std)
    check("target changes when masked values change", not torch.allclose(t1, t2))
    check("target shape is (N,2,C)", tuple(t1.shape) == (4, 2, c), str(tuple(t1.shape)))
    check("total weight is 4*2-1", int(w1.sum().item()) == 7, str(w1.sum().item()))
    check("half-invalid frame excluded", float(w1[-1].sum().item()) == 1.0)
    loss = recon_loss(t1, t2, w1)
    check("recon loss finite", bool(torch.isfinite(loss)))


def backbone_tests(cfg: dict) -> None:
    seed_all(0)
    m = Data2VecModel(cfg, with_teacher=False)
    sd = m.state_dict()
    keep = {k: v for k, v in sd.items()
            if k.startswith(("conv.", "student.")) or k == "mask_emb"}
    try:
        load_backbone_strict(m, {"model": keep}, with_mask_emb=True)
        ok = True
    except RuntimeError:
        ok = False
    check("teacher-free model loads backbone", ok)
    with torch.no_grad():
        before = m.student.layers[0].self_attn.in_proj_weight.clone()
    keep2 = dict(keep)
    keep2["teacher.layers.0.self_attn.in_proj_weight"] = before.clone()
    try:
        load_backbone_strict(m, {"model": keep2}, with_mask_emb=True)
        ok = False
    except RuntimeError:
        ok = True
    check("foreign teacher key rejected", ok)
    m2 = Data2VecModel(cfg, with_teacher=True)
    load_backbone_strict(m2, {"model": keep}, with_mask_emb=True)
    same = all(torch.equal(a, b) for a, b in zip(m2.teacher.parameters(),
                                                 m2.student.parameters()))
    check("teacher reset to the loaded student", same)


def charts(n: int = 4) -> list[int]:
    store = ChartStore("data/osu_cache")
    out = []
    for cid in store.ids:
        try:
            _, nf = parse_chart(str(store.path(cid)), 100)
        except Exception:
            continue
        if nf >= 3200:
            out.append(cid)
        if len(out) >= n:
            break
    return out


def make_inputs(tmp: Path, cfg: dict, ids: list[int], steps: int, batch: int):
    import pandas as pd
    from d2v_main.attributes import ChannelSpec, build_attribute_window, parse_attributes
    from d2v_main.charts import build_window
    store = ChartStore("data/osu_cache", ids=ids)
    spec = ChannelSpec.from_config(cfg)
    rows = []
    for s in range(steps):
        for b in range(batch):
            cid = ids[(s * batch + b) % len(ids)]
            rows.append({"epoch": 0, "step": s * batch + b, "chart_id": int(cid),
                         "start": 0, "valid_len": 1600})
    plan = tmp / "plan.jsonl"
    plan.write_text("".join(json.dumps(r) + chr(10) for r in rows))
    s1 = np.zeros(spec.n_channels); s2 = np.zeros(spec.n_channels); n = 0
    sig = float(cfg["data"]["gaussian_sigma_ms"])
    for r in rows[:batch]:
        p = store.path(r["chart_id"])
        ev, _ = parse_chart(str(p), 100)
        w = build_window(ev, 0, 1600, 100, sig)
        a = build_attribute_window(parse_attributes(p, 100), 0, 1600, 100, spec, sig)
        arr = np.concatenate([w, a], axis=0).astype(np.float64)
        s1 += arr.sum(1); s2 += (arr * arr).sum(1); n += arr.shape[1]
    mean = s1 / n; std = np.sqrt(np.maximum(0, s2 / n - mean * mean))
    stats = tmp / "stats.json"
    stats.write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist()}) + chr(10))
    seed_all(0)
    m = Data2VecModel(cfg)
    torch.save({"model": {k: v for k, v in m.state_dict().items()
                          if k.startswith(("conv.", "student.")) or k == "mask_emb"},
                "cfg": cfg, "seed": 0}, tmp / "init.pt")
    (tmp / "ids.txt").write_text("".join(f"{i}\n" for i in ids))
    return plan, stats


def run_train(tmp: Path, cfg_path: Path, plan: Path, stats: Path, out: Path,
              objective: str, steps: int, extra: list[str] | None = None) -> None:
    cmd = [sys.executable, "-m", "d2v_main.train",
           "--config", str(cfg_path), "--ids-file", str(tmp / "ids.txt"),
           "--osu-dir", "data/osu_cache", "--plan", str(plan),
           "--objective", objective, "--mask-before-conv",
           "--init-backbone", str(tmp / "init.pt"),
           "--target-stats", str(stats), "--out-dir", str(out),
           "--total-steps", str(steps), "--device", "cpu", "--num-workers", "0",
           "--seed", "0", "--mask-seed", "0"]
    if extra:
        cmd += extra
    import os
    env = dict(os.environ)
    env["MKL_THREADING_LAYER"] = "GNU"
    env["MKL_SERVICE_FORCE_INTEL"] = "1"
    env["PYTHONPATH"] = str(ROOT / "data2vec_main") + ":" + str(ROOT) + ":" + env.get("PYTHONPATH", "")
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT))
    if r.returncode != 0:
        print(r.stdout[-3000:]); print(r.stderr[-3000:])
        raise SystemExit(f"train failed ({objective})")
    return


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="a20d_obj_smoke_"))
    print("[smoke] tmp", tmp)
    unit_tests()
    cfg = load_config(ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    cfg["model"].update({"dim": 32, "layers": 2, "heads": 4, "ff_mult": 2,
                         "conv_hidden": 16, "dropout": 0.1})
    cfg["train"].update({"batch_size": 2, "num_workers": 0, "save_every": 0,
                         "log_every": 1, "epochs": 1, "amp": False, "device": "cpu"})
    cfg_path = tmp / "cfg.yaml"
    cfg_path.write_text(dump_config(cfg))
    backbone_tests(cfg)
    ids = charts()
    check("found smoke charts", len(ids) == 4, str(ids))
    plan, stats = make_inputs(tmp, cfg, ids, steps=6, batch=2)
    for obj in ("recon", "data2vec"):
        out = tmp / f"run_{obj}"
        run_train(tmp, cfg_path, plan, stats, out, obj, 3)
        lines = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines() if l.strip()]
        ok = lines and all(np.isfinite(float(l["loss"])) for l in lines)
        check(f"{obj}: 3 steps with finite loss", bool(ok), str([round(l["loss"], 4) for l in lines]))
        mj = json.loads((out / "metrics.json").read_text())
        check(f"{obj}: metrics objective recorded", mj.get("objective") == obj, str(mj.get("objective")))
    bb = tmp / "bb.pt"
    run_train(tmp, cfg_path, plan, stats, tmp / "run_export", "recon", 1,
              extra=["--export-backbone", str(bb)])
    loaded = torch.load(bb, map_location="cpu", weights_only=False)
    keys = set(loaded["model"])
    check("export holds only conv/student",
          all(k.startswith(("conv.", "student.")) for k in keys) and len(keys) > 0,
          str(sorted(keys)[:3]))
    # resume must reproduce the continuous step-3..5 losses bit-for-bit
    # (same schedule horizon: --total-steps 6, early stop via --max-steps)
    full = tmp / "run_recon_full"
    run_train(tmp, cfg_path, plan, stats, full, "recon", 6)
    cont = [json.loads(l) for l in (full / "metrics.jsonl").read_text().splitlines() if l.strip()]
    part = tmp / "run_recon_part"
    run_train(tmp, cfg_path, plan, stats, part, "recon", 6, extra=["--max-steps", "3"])
    resumed = tmp / "run_recon_resumed"
    run_train(tmp, cfg_path, plan, stats, resumed, "recon", 6,
              extra=["--resume", str(part / "checkpoints/last.pt")])
    res = [json.loads(l) for l in (resumed / "metrics.jsonl").read_text().splitlines() if l.strip()]
    m = {int(l["step"]): float(l["loss"]) for l in cont}
    r = {int(l["step"]): float(l["loss"]) for l in res}
    common = sorted(set(m) & set(r))
    same = common and all(abs(m[s] - r[s]) <= 1e-7 for s in common)
    check("resume reproduces continuous losses", bool(same),
          f"steps={common} cont={[m[s] for s in common]} res={[r[s] for s in common]}")
    print("[smoke] failures:", FAIL if FAIL else "none")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
