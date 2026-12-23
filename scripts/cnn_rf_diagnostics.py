"""Single-position receptive-field probes and validation-only raw skip interventions."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr.cnn_history import square_threshold  # noqa: E402
from dcr.cnn_history_train import digest, dump, groups  # noqa: E402
from dcr.cnn_rf import SCALE  # noqa: E402

PROBE_SEED = 20261214
MARGIN = 6100
BANDS = (0, 258, 800, 3000, 6000)
RADII = {"S": 258, "M": 800, "L": 3000, "XL": 6000,
         "H16": 800, "R16": 800, "H60": 3000, "R60": 3000}
SIDES = ("past", "future")
CORE, PHASES = 600, 8  # 6 s per core, a 48 s periodic window.
MAX_FRAMES = 160_000


def select_positions(cache, ids, count=256):
    """Sample charts without replacement, then one distinct eligible 50 Hz onset per chart."""
    eligible = sorted(i for i in ids if cache.frames[i] > 2 * MARGIN)
    order = np.random.default_rng(PROBE_SEED).permutation(eligible)
    points = {}
    for bid in map(int, order):
        _, _, p, n = cache.batch([bid])
        tokens = np.flatnonzero(p[0].numpy() > 0)
        tokens = tokens[(2 * tokens >= MARGIN) & (2 * tokens + MARGIN < int(n[0]))]
        if tokens.size:
            rng = np.random.default_rng([PROBE_SEED, bid])
            points[bid] = int(rng.choice(tokens))
            if len(points) == count:
                return points
    raise ValueError(f"Only {len(points)} eligible validation charts for {count} probes")


def _permute(index, lo, hi, rng):
    """Move synchronized, nonoverlapping 1 s blocks as one random cycle. Leave tails intact."""
    blocks = (hi - lo) // 100
    if blocks < 2:
        return
    order = rng.permutation(blocks)
    target = index[lo:lo+100*blocks].reshape(blocks, 100)
    target[order] = target[np.roll(order, 1)]


def side_index(frames, bid, token, side):
    """Only 800 < distance <= 3000 at 100 Hz, so both 8 s boundary frames are fixed."""
    center = 2 * token
    if center < 3000 or center + 3000 >= frames or side not in SIDES:
        raise ValueError("Invalid probe center or direction")
    index = np.arange(frames)
    lo = center - 3000 if side == "past" else center + 801
    rng = np.random.default_rng([PROBE_SEED, bid, SIDES.index(side), 1])
    _permute(index, lo, lo + 2200, rng)
    return index


def core_index(frames, n, bid, phase):
    """Leave every phase-selected 6 s output core and an 8 s halo untouched.

    Within each intervening gap, randomly permute whole seconds.  Each forward
    pass supplies only the core predictions whose immediate context it preserves.
    """
    if not (0 <= phase < PHASES and 0 < n <= frames):
        raise ValueError("Invalid phase or chart length")
    index = np.arange(frames)
    rng = np.random.default_rng([PROBE_SEED, bid, phase, 2])
    lo = 0
    for start in range(phase * CORE, n, CORE * PHASES):
        _permute(index, lo, start - 800, rng)
        lo = start + CORE + 800
    _permute(index, lo, n, rng)
    return index


def _shuffle(x, rows):
    index = torch.as_tensor(np.stack(rows), device=x.device)
    return x.gather(2, index[:, None].expand_as(x))


def _forward(model, x, od, p, lengths, raw=None):
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        score, details = model(x, od, p, lengths, raw_override=raw, return_details=True)
    return score.float(), details["r"].float()


def _gradient_rows(grad, centers, radius):
    """Absolute Jacobian mass of individual scores. Center frame is not double counted."""
    rows = []
    profile = grad.detach().abs().sum(1).cpu().numpy().astype(np.float64)
    for values, token in zip(profile, centers, strict=True):
        center = 2 * token
        if not np.isfinite(values).all() or values[:center-radius].any() or values[center+radius+1:].any():
            raise ValueError("Nonfinite gradient or support beyond the theoretical radius")
        series = {"center": values[center]}
        for side, offsets in (("past", values[:center][::-1]), ("future", values[center+1:])):
            for left, right in zip(BANDS, BANDS[1:]):
                series[f"{side}_{left}_{right}"] = offsets[left:right].sum()
        rows.append(list(series.values()))
    return np.asarray(rows)


def _distribution(values):
    v = np.asarray(values, dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite intervention")
    return dict(mean=float(v.mean()), median=float(np.median(v)), p95=float(np.quantile(v, .95)),
                maximum=float(v.max()), nonzero=int(np.count_nonzero(v)))


def _gradient_summary(parts):
    matrix = np.concatenate(parts)
    totals = matrix.sum(1)
    names = ["center"] + [f"{side}_{a}_{b}" for side in SIDES for a, b in zip(BANDS, BANDS[1:])]
    positive = totals > 0
    fractions = matrix[positive] / totals[positive, None]
    return dict(total_l1=_distribution(totals),
                mean_l1=dict(zip(names, matrix.mean(0).tolist(), strict=True)),
                mean_chart_fraction=(dict(zip(names, fractions.mean(0).tolist(), strict=True))
                                     if positive.any() else None))


def positions(model, cache, ids, arm, device, count=256):
    """A single VJP suffices because charts do not exchange activations."""
    points = select_positions(cache, ids, count)
    direct = arm.startswith("R")
    gradients = {"all": []}
    if direct:
        gradients.update(cnn=[], raw=[])
    changes = {path: {side: [] for side in SIDES} for path in (["all", "raw"] if direct else ["all"])}
    originals, attention = [], []

    def describe(block, inputs):
        attention.append(block.describe(*inputs))

    for batch in groups(list(points), cache.frames, MAX_FRAMES):
        x, od, p, lengths = [v.to(device) for v in cache.batch(batch)]
        centers = [points[i] for i in batch]
        idx = torch.arange(len(batch), device=device), torch.tensor(centers, device=device)
        x.requires_grad_(True)
        raw = x.detach().requires_grad_(True) if direct else None
        _, r = _forward(model, x, od, p, lengths, raw)
        grads = torch.autograd.grad(r[idx].sum(), (x, raw) if direct else (x,))
        gradients["all"].append(_gradient_rows(sum(grads), centers, RADII[arm]))
        if direct:
            gradients["cnn"].append(_gradient_rows(grads[0], centers, RADII[arm]))
            gradients["raw"].append(_gradient_rows(grads[1], centers, RADII[arm]))
        with torch.no_grad():
            # Compare using identical forward kernels and precision for both inputs.
            layer = getattr(model, "attention", None)
            if layer is not None:
                with layer.register_forward_pre_hook(describe):
                    _, original = _forward(model, x, od, p, lengths)
            else:
                _, original = _forward(model, x, od, p, lengths)
            before = original[idx]
            originals.extend(before.tolist())
            for side in SIDES:
                shuffled = _shuffle(x, [side_index(x.shape[2], i, points[i], side) for i in batch])
                for path in changes:
                    _, after = (_forward(model, x, od, p, lengths, shuffled) if path == "raw"
                                else _forward(model, shuffled, od, p, lengths))
                    changes[path][side].extend((after[idx] - before).abs().tolist())
    shifts = {path: {side: _distribution(vals) for side, vals in result.items()}
              for path, result in changes.items()}
    if RADII[arm] <= 800 and any(summary["maximum"] > 1e-6 for path in shifts.values()
                               for summary in path.values()):
        raise ValueError("Local score changed despite a protected receptive field")
    stats = {k: _distribution([row[k] for row in attention]) for k in attention[0]} if attention else None
    return dict(tokens_50hz=points, count=len(points), probe_seed=PROBE_SEED,
                attention_by_batch=stats, attention_batches=len(attention),
                original_sd=float(np.std(originals)), gradient_lag_units="100 Hz frames, (left, right]",
                gradients={path: _gradient_summary(parts) for path, parts in gradients.items()},
                absolute_score_shift=shifts, intervention="shuffle 1 s blocks 8 < |lag| <= 30 s on one side")


@torch.inference_mode()
def raw_scores(model, cache, ids, device):
    """Reassemble local scores before the same threshold root, keeping weights and masses fixed."""
    before, after = {}, {}
    for batch in groups(ids, cache.frames, MAX_FRAMES):
        x, od, p, lengths = [v.to(device) for v in cache.batch(batch)]
        score, r = _forward(model, x, od, p, lengths)
        altered = torch.zeros_like(r)
        phases = torch.arange(p.shape[-1], device=device).mul(2).div(CORE, rounding_mode="floor") % PHASES
        for phase in range(min(PHASES, (x.size(2) + CORE - 1) // CORE)):
            raw = _shuffle(x, [core_index(x.size(2), cache.frames[i], i, phase) for i in batch])
            _, local = _forward(model, x, od, p, lengths, raw)
            altered = torch.where(phases[None] == phase, local, altered)
        # The CNN path and original onset counts stay fixed.
        perturbed = square_threshold(altered, p, delta=SCALE**2)[0]
        torch.testing.assert_close(score, square_threshold(r, p, delta=SCALE**2)[0], rtol=0, atol=1e-6)
        before.update(zip(batch, score.tolist(), strict=True))
        after.update(zip(batch, perturbed.tolist(), strict=True))
    return before, after


def validation(model, cache, val, dan, arm, device):
    if val.split != "val" or dan.split != "val" or val.ids != dan.ids:
        raise ValueError("Expected matched P4 validation charts")
    before, after = raw_scores(model, cache, val.ids, device)
    shift = _distribution(np.abs(val.vector(before) - val.vector(after)))
    if arm == "R16" and shift["maximum"] > 1e-6:
        raise ValueError("R16 should be insensitive to remote raw shuffling")
    out = dict(absolute_chart_shift=shift, core_seconds=CORE / 100, phases=PHASES,
               intervention="raw skip only, 1 s permutation between cores, 8 s halo, original beta")
    for name, dataset in (("validation", val), ("dan", dan)):
        ref = dataset.evaluate(before)
        perturbed = dataset.evaluate(after, beta=ref["beta"])
        out[name] = dict(original=ref, shuffled=perturbed, delta_nll=perturbed["nll"] - ref["nll"])
    return out


def main():
    from scripts.cnn_rf_train import OUTPUT, load_final

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    parser.add_argument("--arm", required=True, choices=tuple(RADII))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    device = torch.device(args.device)
    model, cache, val, dan = load_final(args.seed, args.arm, device)
    if val.split != "val" or dan.split != "val" or val.ids != dan.ids:
        raise ValueError("Expected matched P4 validation charts")
    model.eval().requires_grad_(False)
    folder = OUTPUT / str(args.seed) / args.arm
    result = dict(seed=args.seed, arm=args.arm, split="val", source_sha256=digest(__file__),
                  checkpoint_sha256=digest(folder / "final.pt"), scale=SCALE,
                  precision="bf16" if device.type == "cuda" else "fp32",
                  positions=positions(model, cache, val.ids, args.arm, device))
    print(args.seed, args.arm, result["positions"]["absolute_score_shift"], flush=True)
    if args.arm.startswith("R"):
        result["raw_validation"] = validation(model, cache, val, dan, args.arm, device)
        print("Raw skip", result["raw_validation"], flush=True)
    dump(folder / "diagnostics.json", result)


if __name__ == "__main__":
    main()
