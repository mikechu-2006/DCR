"""Seed-0 validation interventions on the trained full-chart memory paths.

For each checkpoint evaluate local features and the local gate once. Change only
the four memory channels, then recompute the non-linear chart root and record NLL.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_history_paths import add_paths, parse_paths, validation  # noqa: E402
from dcr.cnn_history import CNNHistory, square_threshold  # noqa: E402
from dcr.cnn_history_data import ChartCache  # noqa: E402
from dcr.cnn_history_eval import _read_scores, paired_contrast  # noqa: E402
from dcr.cnn_history_train import digest, dump, groups  # noqa: E402


def recent(history, hist, lengths, full, width, chunk):
    """Exact last-width history from raw inputs, including a fresh CNN left edge."""
    batch, buckets, _ = full.shape
    if buckets <= width + 1:
        return full
    # For destination b=width+1,...,M-1 take raw buckets [b-width,b).
    # Earlier destinations already see <= width buckets in the full pass.
    windows = hist[:, :, 20:-20].unfold(2, 20 * width, 20).transpose(1, 2)
    tail = []
    for raw in windows.reshape(-1, 12, 20 * width).split(chunk):
        lens = lengths.new_full((len(raw),), raw.size(2))
        u = history.encoder(raw, lens)
        with torch.autocast(hist.device.type, enabled=False):
            u = u.float()
            if history.arm == "C":
                last = history.project(history.gru(u)[1][-1])
            elif history.arm == "B":
                lag = torch.arange(width - 1, -1, -1, device=hist.device)
                powers = torch.exp(lag[:, None] * history.log_decay)
                last = history.project((u * powers).sum(1) * -history.log_decay.expm1())
            else:
                att = history.attention
                q = att.q(u[:, -1:]).view(len(u), 1, 4, 16).transpose(1, 2)
                k = att.k(u).view(len(u), width, 4, 16).transpose(1, 2)
                v = history.project(u).transpose(1, 2).unsqueeze(-1)
                lag = torch.arange(1, width + 1, device=hist.device, dtype=torch.float32)
                bias = att.time_bias[:, (2 * lag.log2()).long().clamp_max(31)]
                last = att._block(q, k, v, bias, width - 1).reshape(len(u), 4)
            tail.append(last)
    valid = 20 * torch.arange(width + 1, buckets, device=hist.device) < lengths[:, None]
    corrected = torch.cat(tail).reshape(batch, -1, 4) * valid[:, :, None]
    return torch.cat([full[:, :width + 1], corrected], dim=1)


def correction(gate, memory):
    return (gate.unflatten(1, (memory.size(1), 10)) * memory[:, :, None]).sum(-1).tanh().flatten(1)


def rms(x, mass):
    return ((x.square().mean(-1) * mass).sum(1) / mass.sum(1).clamp_min(1)).sqrt()


def describe(history, lengths, p, gate, out, short, captures):
    """Each returned scalar is one observation per chart."""
    m, s, w = out["m"], out["s"], out["w"]
    index = torch.arange(m.size(1), device=p.device)
    buckets = (lengths[:, None] + 19) // 20
    valid = index < buckets
    mass = p / p.sum(1, keepdim=True)
    mean = (mass * s).sum(1, keepdim=True)
    mean_m = (m * valid[:, :, None]).sum(1) / buckets
    stats = dict(
        s_mean=mean[:, 0], s_abs=(mass * s.abs()).sum(1),
        s_within_sd=(mass * (s - mean).square()).sum(1).sqrt(),
        s_abs_at_root=(w * s.abs()).sum(1),
        s_sat95=(mass * (s.abs() > 0.95)).sum(1),
        gate_rms=rms(gate, p), memory_rms=rms(m, valid),
        memory_within_rms=rms(m - mean_m[:, None], valid),
        memory_early_rms=rms(m, valid & (index * 4 < buckets)),
        memory_late_rms=rms(m, valid & (index * 4 >= 3 * buckets)),
        memory_diff13_rms=rms(m - short, valid),
        s_diff13_abs=(mass * (s - correction(gate, short)).abs()).sum(1),
    )
    if history.arm == "C":
        # PyTorch's z (middle third) directly multiplies the previous state.
        # It does not measure the total derivative through the candidate path.
        u, hidden = captures["u"][:, :-1].float(), captures["hidden"]
        prev = F.pad(hidden[:, :-1], (0, 0, 1, 0))
        z = (F.linear(u, history.gru.weight_ih_l0.chunk(3)[1])
             + F.linear(prev, history.gru.weight_hh_l0.chunk(3)[1])).sigmoid()
        use = valid[:, 1:]
        stats.update(
            gru_hidden_rms=rms(hidden, use),
            gru_carry_z=(z.mean(-1) * use).sum(1) / use.sum(1).clamp_min(1),
            gru_carry_gt95=((z > 0.95).float().mean(-1) * use).sum(1) / use.sum(1).clamp_min(1),
            gru_hidden_sat95=((hidden.abs() > 0.95).float().mean(-1) * use).sum(1)
            / use.sum(1).clamp_min(1),
        )
    return stats


def summary(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise FloatingPointError("Nonfinite memory diagnostic")
    return dict(mean=float(x.mean()), sd=float(x.std()), p10_p50_p90=np.quantile(x, [.1, .5, .9]).tolist())


def compare(val, scores, beta, frames):
    original = val.vector(scores["original"])
    original_fixed = val.evaluate(scores["original"], beta=beta)["nll"]
    original_refit = val.evaluate(scores["original"])["nll"]
    losses = val.losses(original, beta)
    short = (frames[val.ia] <= 12000) & (frames[val.ib] <= 12000)
    results = {}
    for name, by_id in scores.items():
        vec = val.vector(by_id)
        fit = val.evaluate(by_id)
        fixed = val.evaluate(by_id, beta=beta)
        row = dict(beta_refit=fit["beta"], nll_refit=fit["nll"], nll_fixed=fixed["nll"],
                   acc_record=fit["acc_record"], score_minus_original=summary(vec - original),
                   delta_nll_fixed=fixed["nll"] - original_fixed,
                   delta_nll_refit=fit["nll"] - original_refit)
        if name != "original":
            row["paired_fixed"] = paired_contrast(val, (val.losses(vec, beta) - losses)[None], short)
        results[name] = row
    return results


@torch.no_grad()
def probe(model, cache, val, device, max_frames, chunk):
    history = model.history
    by_id = {}
    saved, diagnostics, scores = [], {}, {}
    batches = list(groups(val.ids, cache.frames, max_frames))
    for ids in batches:
        x, hist, p, lengths = (t.to(device) for t in cache.batch(ids))
        captures = {}

        def capture(name):
            def hook(module, inputs, output):
                captures[name] = output[0] if name == "hidden" else output
            return hook

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            with ExitStack() as stack:
                stack.enter_context(history.gate.register_forward_hook(capture("gate")))
                if model.arm == "C":
                    stack.enter_context(history.encoder.register_forward_hook(capture("u")))
                    stack.enter_context(history.gru.register_forward_hook(capture("hidden")))
                original, out = model(x, hist, p, lengths, return_details=True)
            m = out["m"]
            short = recent(history, hist, lengths, m, 13, chunk)
            last = recent(history, hist, lengths, m, 1, chunk)
        gate, d = captures["gate"].float(), out["d"]
        stats = describe(history, lengths, p, gate, out, short, captures)
        for name, values in stats.items():
            diagnostics.setdefault(name, []).append(values)
        delayed = F.pad(m, (0, 0, 13, 0))[:, :m.size(1)]
        alternatives = {"recent1": last, "recent13": short, "delay13": delayed}
        changed = {name: d + correction(gate, state) for name, state in alternatives.items()}
        # Vectorize several independent threshold solves on a common time grid.
        packed = torch.cat([d, *changed.values()])
        roots, _ = square_threshold(packed, p.repeat(len(changed) + 1, 1))
        for name, values in zip(["original", "zero", *changed], [original, *roots.chunk(len(changed) + 1)]):
            scores.setdefault(name, {}).update(zip(ids, values.tolist()))
        for i, chart in enumerate(ids):
            by_id[chart] = m[i, :(cache.frames[chart] + 19) // 20]
        # These small tensors are enough for a cross-chart intervention. No
        # need to run the CNN, gate or long recurrent sequence again.
        saved.append((ids, d, p, gate))

    order = sorted(val.ids, key=lambda i: (cache.frames[i], i))
    donors = dict(zip(order, order[1:] + [order[-2]]))
    for ids, d, p, gate in saved:
        buckets = d.size(1) // 10
        other = [by_id[donors[i]][:buckets] for i in ids]
        memory = torch.stack([F.pad(z, (0, 0, 0, buckets - len(z))) for z in other])
        root, _ = square_threshold(d + correction(gate, memory), p)
        scores.setdefault("other_chart", {}).update(zip(ids, root.tolist()))
    return scores, {k: summary(torch.cat(v).cpu().numpy()) for k, v in diagnostics.items()}


def run_branch(path, cache, val, device, chunk):
    stage, arm = path.parent.name, path.name
    state = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
    cfg = state["config"]
    if ((cfg["seed"], cfg["stage"], cfg["arm"]) != (0, stage, arm)
            or state["step"] != cfg["stop"]):
        raise ValueError(f"Unexpected checkpoint identity or exposure: {path}")
    if cfg["cache_sha256"] != digest(cache.directory / "index.json"):
        raise ValueError("Mismatched input cache")
    model = CNNHistory(arm, 0, cfg["query_chunk"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    archive, frames = _read_scores(path / "val_scores.csv", val)
    if not np.array_equal(frames, [cache.frames[i] for i in val.ids]):
        raise ValueError("Chart durations differ from archived validation")
    beta = state["val"]["beta"]
    archive_fixed = val.evaluate(archive, beta)
    if not np.isclose(archive_fixed["nll"], state["val"]["nll"], atol=1e-8, rtol=1e-6):
        raise ValueError("Checkpoint validation mismatch")
    scores, stats = probe(model, cache, val, device, cfg["max_frames"], chunk)
    actual, expected = val.vector(scores["original"]), val.vector(archive)
    error = actual - expected
    precision = "bf16" if device.type == "cuda" else "fp32"
    if precision == cfg["precision"]:
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
    metrics = compare(val, scores, beta, frames)
    archive_refit = val.evaluate(archive)
    audit = dict(archive_precision=cfg["precision"], probe_precision=precision,
                 archive_fixed=archive_fixed, archive_refit=archive_refit,
                 score_error=summary(error), mean_abs_error=float(np.abs(error).mean()),
                 score_correlation=float(np.corrcoef(actual, expected)[0, 1]),
                 delta_nll_fixed=metrics["original"]["nll_fixed"] - archive_fixed["nll"],
                 delta_nll_refit=metrics["original"]["nll_refit"] - archive_refit["nll"])
    return dict(sha256=digest(path / "final.pt"), archive_max_abs_error=float(np.abs(error).max()),
                archive_comparison=audit, beta_fixed=beta, metrics=metrics, diagnostics=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--window-batch", type=int, default=4096)
    parser.add_argument("--branches", nargs="+", default=["joint/C", "frozen/C", "joint/B", "joint/D", "joint/E"],
                        choices=[f"{s}/{a}" for s in ("joint", "frozen") for a in "BCDE"])
    args = parse_paths(parser)
    if args.window_batch <= 0 or len(set(args.branches)) != len(args.branches):
        parser.error("Provide a positive window batch and distinct branches")
    device = torch.device(args.device)
    val = validation(args.legacy)
    cache = ChartCache(args.cache_dir)
    result = dict(seed=0, split="val", coverage=val.coverage, branches={},
                  interventions={
                      "zero": "Drop s and retain the checkpoint's own local scores.",
                      "recent1": "Rebuild the most recent completed 0.2 s from raw history with zero left context.",
                      "recent13": "Same for 2.6 s. Prefixes of at most 13 buckets remain unchanged.",
                      "delay13": "Use the same chart's memory from 2.6 s earlier. Zero at the beginning.",
                      "other_chart": "Use next chart in (duration, ID) order at the same time. Longest uses previous with zero extension.",
                  },
                  weighting="Equal chart summaries. Within each chart s and gate use onset mass, memory uses valid buckets, s_abs_at_root uses implicit root weights.",
                  contrast="Intervention minus recomputed original. Fixed beta and paired intervals use the archived validation scale. Refits use validation only.")
    for key in args.branches:
        branch = run_branch(args.run_dir / "0" / key, cache, val, device, args.window_batch)
        result["branches"][key] = branch
        print(key, "max score difference", branch["archive_max_abs_error"],
              {k: v["nll_refit"] for k, v in branch["metrics"].items()}, flush=True)
    output = args.output or args.run_dir / "memory_seed0.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    dump(output, result)


if __name__ == "__main__":
    main()
