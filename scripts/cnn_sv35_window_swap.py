"""Frozen validation-only window changes on trained H16 and H120."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_window as w  # noqa: E402


def folder(seed, arm):
    return w.OUTPUT / str(seed) / "swap" / arm


@torch.inference_mode()
def swap(ctx, seed, arm):
    out = folder(seed, arm)
    out.mkdir(exist_ok=True, parents=True)
    original = w.OUTPUT / str(seed) / arm
    model, cfg = w.paired(ctx, arm)
    state, row = w.rf.load_checkpoint(original, cfg)
    model.load_state_dict(state)
    device = torch.device("cuda")
    model.to(device).eval()
    cache, ds = ctx[:2]
    source = pd.read_csv(
        original / "val_scores.csv", float_precision="round_trip", index_col=0
    )
    report = dict(
        seed=seed,
        train=arm,
        split="val",
        checkpoint=row["checkpoint_sha256"],
        runtime=w.runtime(),
        script=w.train.digest(__file__),
        masks={},
    )
    for target in (arm, "H60", "H16" if arm == "H120" else "H120"):
        w.set_radius(model, target)
        raw = w.rf.predict(model, cache, ds.ids, device)
        values = ds.vector(raw)
        if target == arm:
            np.testing.assert_array_equal(source.loc[ds.ids, "score"], values)
        path = out / (target + ".csv")
        frame = pd.DataFrame(
            dict(
                beatmap_id=ds.ids,
                score=values,
                n_frames=[cache.frames[i] for i in ds.ids],
            )
        )
        w.train.save_file(path, lambda p: frame.to_csv(p, index=False))
        result = dict(
            sha256=w.train.digest(path),
            radius=model.radius,
            field=model.field,
            frozen=ds.evaluate(raw, beta=row["validation"]["beta"]),
        )
        report["masks"][target] = result
        print(seed, arm, target, result["frozen"], flush=True)
    w.train.dump(out / "swap.json", report)


def main():
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    for seed in range(3):
        ctx = w.base.prepare(seed)
        for arm in w.NEW:
            done = folder(seed, arm) / "swap.json"
            if done.exists():
                if json.loads(done.read_text())["script"] != w.train.digest(__file__):
                    raise ValueError(f"Stale result {done}")
                continue
            swap(ctx, seed, arm)


if __name__ == "__main__":
    main()
