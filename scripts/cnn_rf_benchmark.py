"""GPU-only P4 smoke checks. Updates are discarded and do not seed formal training."""
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_rf import ARMS, ReceptiveCNN  # noqa: E402
from dcr import cnn_history_train as train  # noqa: E402
from scripts import cnn_input_train as old  # noqa: E402
from scripts.cnn_rf_stats import STATS  # noqa: E402


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for benchmarking")
    device = torch.device("cuda")
    stats = json.loads(STATS.read_text())
    cache, val, plan, cfg = old.prepare(0, old.OD_TABLE, old.data.CACHE_DIR)
    ids = set(i for row in plan for i in row[0])
    longest = max(set(cache.od), key=cache.frames.get)
    group = [longest, min(ids, key=cache.frames.get)]
    print("longest real train/val chart in frames", cache.frames[longest], flush=True)
    results = {}
    for arm in ARMS:
        model = ReceptiveCNN(arm, 0, stats).to(device)
        optimizer = train.optimizer_for(model, "joint")
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * .1
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            first = train.forward(model, cache, group, device)
            if arm == "S":
                baseline = first.clone()
            if model.attention is not None:
                torch.testing.assert_close(first, baseline, atol=0, rtol=0)
        item = [group, *[v[:1].copy() for v in plan[0][1:]]]
        for arr, value in zip(item[1:], (0, 1, 1., 1.), strict=True):
            arr[:] = value
        loss, norm = train.train_step(model, optimizer, cache, item, device, 40000)
        times = []
        for row in plan[:50]:
            tick = time.perf_counter()
            loss, norm = train.train_step(model, optimizer, cache, row, device, cfg["max_frames"])
            if not math.isfinite(loss+norm):
                raise FloatingPointError(arm)
            times.append(time.perf_counter()-tick)
        if model.attention is not None and not model.attention.qkv.weight.grad.abs().max().item():
            raise RuntimeError("Missing QKV gradients")
        results[arm] = dict(median_s=statistics.median(times), mean_s=statistics.mean(times),
                            peak_gib=torch.cuda.max_memory_allocated()/2**30,
                            params=sum(p.numel() for p in model.parameters()), field=model.field)
        print(arm, results[arm], flush=True)
        train.dump(STATS.parent / "benchmark.json", results)


if __name__ == "__main__":
    main()
