"""Paired H60 continuation from the S readout-only and no-OD checkpoints."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_train as rf, cnn_rf_transfer as transfer  # noqa: E402
from scripts import cnn_rf_diagnostics as diag  # noqa: E402

OUTPUT = rf.OUTPUT / "h60_od"
ROUTES = {"head": "od_head", "zero": "od_control"}


class Routed(rf.ReceptiveCNN):
    """Both arms retain a zero plane. Only head receives standardized OD after pooling."""

    def __init__(self, arm, seed, stats, route):
        if arm not in ("S", "H60") or route not in ROUTES:
            raise ValueError("Expected S or H60 with head or zero OD")
        super().__init__(arm, seed, stats)
        if route == "head":
            self.od_slope = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x, od, p, lengths, *, return_details=False, **kwargs):
        score, info = super().forward(x, torch.zeros_like(od), p, lengths, return_details=True, **kwargs)
        if hasattr(self, "od_slope"):
            shift = self.od_slope * od.to(score)
            score = score + shift
            info["shift"] = shift
        return (score, info) if return_details else score


def validate_od(state, route):
    if state["local.conv1.weight"][:, 14].count_nonzero():
        raise ValueError("OD plane is not zero")
    if ("od_slope" in state) != (route == "head"):
        raise ValueError("Unexpected OD head")
    alpha = float(state["od_slope"].item()) if route == "head" else 0.
    if not math.isfinite(alpha):
        raise ValueError("Invalid OD coefficient")
    return alpha


def build(ctx, route):
    seed, stats = ctx[-1]["seed"], ctx[4]
    _, source = rf.initialize(ctx, "S", "warm")
    tag = "head" if route == "head" else "control"
    key = f"{tag}_sha256"
    source.update(od_input=route, parameters=source["parameters"] + int(route == "head"))
    source[key] = rf.train.digest(Path(__file__).with_name(f"cnn_rf_od_{tag}.py"))
    state, row = rf.load_checkpoint(rf.OUTPUT / ROUTES[route] / str(seed), source)
    alpha = validate_od(state, route)
    if route == "head" and alpha != row["od_slope"]:
        raise ValueError("OD coefficient differs from recorded warm score model")
    warm = Routed("S", seed, stats, route)
    warm.load_state_dict(state)

    # Reconstruct the original training contract. Discard the input-OD weights.
    _, cfg = rf.initialize(ctx, "H60", "joint")
    original = json.loads((rf.OUTPUT / str(seed) / "H60/config.json").read_text())
    for field, value in cfg.items():
        if field != "warm_loss" and original[field] != value:
            raise ValueError(f"Unmatched original H60 field {field}")
    model = Routed("H60", seed, stats, route)
    if rf.old.state_digest(model.attention) != original["attn_init_sha256"]:
        raise ValueError("Different attention initialization")
    model.local.load_state_dict(warm.local.state_dict())
    if route == "head":
        with torch.no_grad():
            model.od_slope.copy_(warm.od_slope)
    cfg.update(od_input=route, parameters=sum(p.numel() for p in model.parameters()),
               warm_sha256=row["checkpoint_sha256"], warm_od_slope=alpha,
               warm_source_probe=row["probes"][-1], warm_code_sha256=source[key],
               route_sha256=rf.train.digest(__file__), adapter_sha256=rf.train.digest(transfer.__file__),
               runtime=original["transfer"]["runtime"])
    return warm, model, cfg


def fit_route(seed, route):
    folder = OUTPUT / str(seed) / route
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    with (folder / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ctx = transfer.prepare(seed, device)
        warm, model, cfg = build(ctx, route)
        if transfer.runtime() != cfg["runtime"]:
            raise ValueError("Use the same runtime as the original H60 continuation")
        before = cfg["warm_source_probe"]
        first = (before["step"], before["views"])
        if first != rf.data.SCHEDULES[seed][0]:
            raise ValueError("Unexpected S warm schedule")
        expected, fingerprint = transfer.measured_probe(warm.to(device), ctx[0], ctx[3], device, *first)
        del warm
        cfg.update(warm_loss=expected["loss"], warm_score_sha256=fingerprint)
        print("Warm", route, seed, expected, "alpha", cfg["warm_od_slope"], flush=True)

        def verify_probe(net, cache, plan, dev, step, views):
            if (step, views) != first:
                return transfer._probe(net, cache, plan, dev, step, views)
            actual, digest = transfer.measured_probe(net, cache, plan, dev, step, views)
            if actual != expected or digest != fingerprint:
                raise ValueError("Attention insertion changed S predictions")
            print("Verified initial chart scores", actual["charts"], digest, flush=True)
            return dict(actual, score_sha256=digest)

        # Only construction and the first probe differ from the original 200k continuation.
        with patch.object(rf, "initialize", return_value=(model, cfg)), patch.object(rf, "probe", verify_probe):
            rf.fit(folder, ctx, "H60", "joint", device)
        state, row = rf.load_checkpoint(folder, cfg)
        alpha = validate_od(state, route)
        if row["probes"][0]["score_sha256"] != fingerprint:
            raise ValueError("Checkpoint did not pass the insertion check")
        model.load_state_dict(state)
        model.to(device).eval().requires_grad_(False)
        print("Finished H60", route, seed, "alpha", alpha, row["dan"], flush=True)
        path = folder / "diagnostics.json"
        meta = dict(arm="H60", seed=seed, split="val", scale=.4, od_input=route, od_slope=alpha,
                    precision="bf16", checkpoint_sha256=row["checkpoint_sha256"],
                    source_sha256=rf.train.digest(diag.__file__))
        if path.is_file() and all(json.loads(path.read_text()).get(k) == v for k, v in meta.items()):
            return
        positions = diag.positions(model, ctx[0], ctx[1].ids, "H60", device)
        rf.train.dump(path, dict(meta, positions=positions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(3))
    parser.add_argument("--route", required=True, choices=tuple(ROUTES))
    args = parser.parse_args()
    os.umask(0o077)
    # Bound the CUDA allocator to 7.5 GiB on the shared A4500. Original peaks were ~5.6 GiB.
    torch.cuda.set_per_process_memory_fraction(min(1., 7.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    fit_route(args.seed, args.route)
