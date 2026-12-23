"""Analytic matrix FLOPs on SV35, including the actual padding and replay schedule.

Run from the repo root with python -B scripts/cnn_sv35_cost.py. Uses only the
locked training schedule and label-free chart lengths. No model inference or GPU.
"""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dcr import cnn_p4 as p4  # noqa: E402
from scripts import cnn_sv35_train as job  # noqa: E402
from scripts.cnn_sv35_window import RADII as REPLAY_RADII  # noqa: E402

OUT = p4.RUN_DIR / "window/cost"
MAX_FRAMES = job.rf.MAX_FRAMES
RADII = {k: REPLAY_RADII[k] for k in ("H16", "H60", "H120")}
SIZES = (16, 30, 60, 120, 180, 240, 300, 480)


def pair_count(tokens, radius):
    """Number of valid ordered Q-K position pairs per head, diagonal included."""
    if tokens < 1 or radius < 0:
        raise ValueError((tokens, radius))
    r = min(tokens - 1, radius)
    return tokens * (2 * r + 1) - r * (r + 1)


def architecture():
    """Inspect the same module as the SV35 trainer. Dense MAC counts include zero slots."""
    model = job.NoSV("H60", 0, {"mean": [0.0] * 20, "std": [1.0] * 20})
    local, attn = model.local, model.attention

    def params(*layers):
        return sum(p.numel() for layer in layers for p in layer.parameters())

    detail = dict(
        qkv=params(attn.qkv),
        output=params(attn.out),
        norm=params(attn.norm1, attn.ffn[0]),
        ffn=params(attn.ffn[1], attn.ffn[3]),
    )
    weights = dict(
        conv1=2 * local.conv1.weight.numel(),
        conv2=2 * local.conv2.weight.numel(),
        conv3=local.conv3.weight.numel(),
        blocks=sum(
            block.temporal.weight.numel() + block.point.weight.numel()
            for block in local.blocks
        ),
        head=local.head.weight.numel(),
        projections=attn.qkv.weight.numel() + attn.out.weight.numel(),
        ffn=attn.ffn[1].weight.numel() + attn.ffn[3].weight.numel(),
    )
    dim = attn.out.in_features
    if (
        sum(detail.values()) != params(attn)
        or dim != 96
        or model.field != 6001
        or params(model) != 578274
        or local.conv3.stride != (2,)
        or len(local.blocks) != 12
    ):
        raise ValueError("Unexpected architecture")
    return dict(
        params=params(model),
        block_params=params(attn),
        detail=detail,
        cnn_od_params=params(model) - params(attn),
        width=dim,
        heads=4,
        mac_per_padded_token=weights,
    )


def cost(arch, padded, pairs, hybrid=True):
    """FMA = 2 FLOPs. Return forward FLOPs for dense and windowed operations."""
    mac = arch["mac_per_padded_token"]
    cnn = (
        2 * padded * sum(mac[k] for k in ("conv1", "conv2", "conv3", "blocks", "head"))
    )
    proj = 2 * padded * mac["projections"] if hybrid else 0
    ffn = 2 * padded * mac["ffn"] if hybrid else 0
    core = 4 * arch["width"] * pairs if hybrid else 0
    block = proj + core + ffn
    return dict(
        cnn=cnn, projections=proj, ffn=ffn, qk_av=core, block=block, total=block + cnn
    )


def single_chart(arch):
    for sec in SIZES:
        t = sec * 50
        for name, r in REPLAY_RADII.items():
            pairs = pair_count(t, r)
            vals = cost(arch, t, pairs)
            yield dict(
                model=name,
                seconds=sec,
                tokens=t,
                radius=r,
                max_keys=2 * r + 1,
                position_pairs=pairs,
                dense_fraction=pairs / t**2,
                **{f"{key}_gflop": x / 1e9 for key, x in vals.items()},
                block_share=vals["block"] / vals["total"],
            )


def batch_stats(frames, ids, tracked_radii):
    """Include each chart once per update, as in train_step. Replay uses unrounded frames."""
    groups = list(job.train.groups(ids, frames, MAX_FRAMES))
    lengths = [((frames[i] + 1) // 2) for i in ids]
    sizes = [(len(g), max(frames[i] for i in g)) for g in groups]
    padded = sum(n * ((t + 19) // 20) * 10 for n, t in sizes)
    count = Counter(
        charts=len(ids),
        batches=len(groups),
        valid=sum(lengths),
        padded=padded,
        dense_pairs=sum(t * t for t in lengths),
    )
    for k, r in tracked_radii.items():
        count[k] = sum(pair_count(t, r) for t in lengths)
    if sum(n * t for n, t in sizes) > MAX_FRAMES * 1.5:
        count.update({"extra_" + k: v for k, v in count.items()})
        count["replays"] = 1
    return count


def totals(plan, frames, radii):
    counts = Counter()
    for ids, ia, *_ in plan:
        counts.update(batch_stats(frames, ids, radii))
        counts.update(steps=1, comparisons=len(ia))
    return counts


def training_row(arch, seed, name, counts):
    hybrid = name in RADII
    values = cost(arch, counts["padded"], counts[name], hybrid)
    extra = cost(arch, counts["extra_padded"], counts["extra_" + name], hybrid)
    # A linear layer's parameter/input gradients each cost ~1 forward.
    # The first convolution does not backpropagate to fixed chart inputs.
    first = 2 * arch["mac_per_padded_token"]["conv1"] * counts["padded"]
    standard = 3 * values["total"] - first + extra["total"]
    # Typical FlashAttention backward reconstructs the attention weights via QK^T.
    recompute = values["qk_av"] // 2
    return dict(
        seed=seed,
        model=name,
        steps=counts["steps"],
        comparisons=counts["comparisons"],
        chart_occurrences=counts["charts"],
        microbatches=counts["batches"],
        valid_tokens=counts["valid"],
        padded_tokens=counts["padded"],
        padding_share=1 - counts["valid"] / counts["padded"],
        position_pairs=counts[name],
        dense_fraction=counts[name] / counts["dense_pairs"],
        replay_steps=counts["replays"],
        extra_replay_tokens=counts["extra_padded"],
        extra_replay_pairs=counts["extra_" + name],
        **{f"forward_{k}_flop": v for k, v in values.items()},
        block_share=values["block"] / values["total"],
        replay_forward_flop=extra["total"],
        train_basic_flop=standard,
        backward_qk_recompute_flop=recompute,
        train_flash_estimate_flop=standard + recompute,
    )


def store_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    for n in (1, 2, 59, 271, 272, 1372, 9000):
        for radius in (0, *REPLAY_RADII.values(), 9999):
            exact = sum(min(n, t + radius + 1) - max(0, t - radius) for t in range(n))
            if pair_count(n, radius) != exact:
                raise ValueError("Invalid attention pair calculation")
    arch = architecture()
    frames = p4.ChartCache().frames
    rows = []
    manifest = p4.manifest()
    for seed in range(3):
        plan = p4.training_plan(seed)
        spec = manifest["plans"][str(seed)]
        (cut, warm), (end, final) = spec["warm"], spec["end"]
        base = totals(plan[:cut], frames, {})
        joint = totals(plan[cut:end], frames, RADII)
        if (
            len(plan) != end
            or base["comparisons"] != warm
            or joint["comparisons"] != final - warm
        ):
            raise ValueError(f"Unmatched training schedule for seed {seed}")
        rows.append(training_row(arch, seed, "S_warm", base))
        rows.extend(training_row(arch, seed, name, joint) for name in RADII)
    summary = dict(
        protocol=p4.PROTOCOL,
        plans=manifest["plans"],
        max_frames=MAX_FRAMES,
        architecture=arch,
        radii=RADII,
        theoretical_field_seconds={
            k: (517 + 4 * r) / 100 for k, r in REPLAY_RADII.items()
        },
        scope="Optimization steps only. No probes, validation, test, pointwise ops or optimizer.",
        convention="2 FLOPs/MAC. CUDA packed QK/AV, padded linear and conv, 1 extra QK for Flash backward.",
    )
    samples = list(single_chart(arch))
    OUT.mkdir(parents=True, exist_ok=True)
    store_csv(OUT / "single.csv", samples)
    store_csv(OUT / "schedule.csv", rows)
    (OUT / "spec.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(arch)
    for name in ("S_warm", *RADII):
        selected = [r for r in rows if r["model"] == name]
        avg = sum(r["train_flash_estimate_flop"] for r in selected) / len(selected)
        print(name, "mean training PFLOP", round(avg / 1e15, 4))
    print(OUT)


if __name__ == "__main__":
    main()
