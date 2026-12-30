"""Matrix FLOPs for the archived S24 schedules, no training or validation labels."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_sv35_raster as raster
from scripts import cnn_sv35_cost as cost, cnn_sv35_s24_train as s

BASE = s.f.p4.RUN_DIR
EVENTS = BASE / "htdt/remote/events.npz"


def arch(stem, width):
    # Same 12 residual blocks and 2x FFN expansion. 24 channels per head.
    assert width % 24 == 0
    mac = dict(
        conv1=2 * 15 * stem * 5,
        conv2=2 * stem**2 * 5,
        conv3=5 * stem * width,
        blocks=12 * 4 * width**2,
        head=width,
        projections=4 * width**2,
        ffn=4 * width**2,
    )
    # Count biases, normalisations, scalar parameters, OD, d and u heads.
    total = 5 * stem**2 + 77 * stem + 5 * stem * width + 56 * width**2 + 64 * width + 5
    return dict(params=total, width=width, heads=width // 24, mac_per_padded_token=mac)


def statistics(draws, cache, shifted, cfg):
    counts = Counter()
    assert (
        cfg["max_frames"] == cost.MAX_FRAMES and cfg["jitter"] and cfg["phase_ms"] == 20
    )
    assert cfg["plan"] == s.train.plan_digest(draws) and cfg["steps"] == len(draws)
    assert (
        cfg["warmup"] == "S24"
        and cfg["period_rule"] == "C"
        and cfg["sampling_arm"] == "L1"
    )
    for step, (ids, ia, *_) in enumerate(draws, cfg["offset"]):
        cache.set_step(step)
        groups = list(s.train.groups(ids, cache.frames, cost.MAX_FRAMES))
        replay = (
            sum(len(g) * max(cache.frames[i] for i in g) for g in groups)
            > 1.5 * cost.MAX_FRAMES
        )
        ct = Counter(charts=len(ids), batches=len(groups), steps=1, comparisons=len(ia))
        for g in groups:
            frames = [shifted[i][cache.offset_ms(i)] for i in g]
            ct["padded"] += len(g) * ((max(frames) + 19) // 20) * 10
            for n in frames:
                t = (n + 1) // 2
                ct["valid"] += t
                ct["dense_pairs"] += t * t
                ct["H60"] += cost.pair_count(t, cost.RADII["H60"])
        if replay:
            counts.update(extra_padded=ct["padded"], extra_H60=ct["H60"], replays=1)
        counts.update(ct)
    return counts


def main():
    ref = cost.architecture()
    models = [arch(64, 96), arch(96, 168)]
    assert models[0]["mac_per_padded_token"] == ref["mac_per_padded_token"]
    assert models[0]["params"] == ref["params"] + 99 == 578373
    print("final parameters", [m["params"] for m in models], flush=True)
    digest = s.train.digest(EVENTS)
    cache = raster.RasterCache(archive=EVENTS, jitter=True)
    shifted = {
        i: [raster._length(cache.events(i), offset) for offset in range(20)]
        for i in s.f.p4.chart_table().query("split=='train'").index
    }
    estimates = []
    for seed in range(3):
        cache.seed = seed

        def load(path):
            return s.f.exp.schedule.unpack(path / f"{seed}.npz")

        warm = load(s.PLAN)
        joint = load(BASE / "lambda30/plans/L1")[len(warm) :]
        extension = load(BASE / "factor50/plans/D")
        final = load(s.ROOT / "to90/plans")
        folders = [
            f"D/A/{seed}/warm",
            f"D/A/{seed}/joint",
            f"D/bt/{seed}",
            f"to90/{seed}",
        ]
        total = np.zeros(2)
        views = 0
        for idx, (folder, draws) in enumerate(
            zip(folders, [warm, joint, extension, final], strict=True)
        ):
            cfg = s.job.read(s.ROOT / folder / "config.json")
            assert cfg["events"] == digest and cfg["seed"] == seed
            ct = statistics(draws, cache, shifted, cfg)
            views += ct["comparisons"]
            assert views == cfg["total_views"]
            for j, m in enumerate(models):
                row = cost.training_row(m, seed, "H60" if idx else "S_warm", ct)
                total[j] += row["train_flash_estimate_flop"] / 1e15
        estimates.append(total)
        print("seed, draws, PFLOPs [base, wide]", seed, views, total, flush=True)
    base, wide = np.array(estimates).T
    print("wide mean / base trio", wide.mean() / base.sum())
    print(
        "120s forward GFLOPs",
        [
            cost.cost(m, 6000, cost.pair_count(6000, cost.RADII["H60"]))["total"] / 1e9
            for m in models
        ],
    )


if __name__ == "__main__":
    main()
