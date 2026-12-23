"""GPU timing of a single H block and the whole network on identical 180 s crops."""

from pathlib import Path
import json
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_window as window  # noqa: E402


def time_block(module, args, backward, repetitions=25):
    module.train(backward)

    def run():
        module.zero_grad(set_to_none=True)
        args[0].grad = None
        with torch.set_grad_enabled(backward):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = module(*args)
            if backward:
                out.float().sum().backward()
        return out.detach()

    for _ in range(6):
        result = run()
    if not result.isfinite().all():
        raise ValueError("Nonfinite output")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(repetitions + 1)]
    events[0].record()
    for event in events[1:]:
        run()
        event.record()
    torch.cuda.synchronize()
    times = [start.elapsed_time(end) for start, end in zip(events, events[1:])]
    return dict(
        ms=float(np.median(times)),
        p25=float(np.percentile(times, 25)),
        p75=float(np.percentile(times, 75)),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )


def main():
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    ctx = window.base.prepare(0)
    model, cfg = window.base.initialize(ctx, "H60", "joint")
    state, row = window.rf.load_checkpoint(window.base.OUTPUT / "0/H60", cfg)
    model.load_state_dict(state)
    model.cuda()
    t, batch = 18000, 8
    ids = sorted(
        (
            i
            for i in window.base.p4.chart_table().query("split=='train'").index
            if ctx[0].frames[i] >= t
        ),
        key=ctx[0].frames.get,
    )[:batch]
    x, od, p, _ = ctx[0].batch(ids)
    x = x[:, :, :t].contiguous().cuda()
    x[:, 17:19].zero_()
    p = p[:, : t // 2].contiguous().cuda()
    lengths = torch.full((batch,), t, dtype=torch.long, device="cuda")
    args = x, od.cuda(), p, lengths
    hidden = []

    def capture(module, inputs):
        hidden.append(inputs[0].detach())

    handle = model.attention.register_forward_pre_hook(capture)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model(*args)
    handle.remove()
    block_args = hidden[0].requires_grad_(), x, lengths
    report = dict(
        runtime=window.runtime(),
        checkpoint=row["checkpoint_sha256"],
        shape=list(x.shape),
        unit="ms/batch",
        repetitions=25,
        warmups=6,
        script=window.train.digest(__file__),
        timings={},
    )
    for name in ("H16", "H60", "H120"):
        window.set_radius(model, name)
        timings = {}
        for level, module, inputs in (
            ("block", model.attention, block_args),
            ("model", model, args),
        ):
            for backward in [False, True]:
                key = level + ("_fwd_bwd" if backward else "_fwd")
                timings[key] = time_block(module, inputs, backward)
        report["timings"][name] = timings
        print(name, timings, flush=True)
    path = window.OUTPUT / "bench.json"
    window.train.dump(path, report)
    print(json.dumps(report["runtime"]))


if __name__ == "__main__":
    main()
