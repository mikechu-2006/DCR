"""One-step AdamW direction probes at fixed H60 weights and optimizer states."""

import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_fullgrad as f, cnn_sv35_seed_train as job  # noqa: E402


class Probe:
    """Take actual torch steps, restoring parameters and optimizer tensors each time."""

    def __init__(self, model, opt, total):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = opt
        self.total = total
        self.original = [p.detach().clone() for p in self.params]
        self.buffers = [
            (v, v.clone()) for state in opt.state.values() for v in state.values()
        ]
        if {p for g in opt.param_groups for p in g["params"]} != set(self.params):
            raise ValueError("Parameter coverage mismatch")

    @torch.no_grad()
    def measure(self):
        self.opt.step()
        delta = torch.cat(
            [(p - prev).flatten() for p, prev in zip(self.params, self.original)]
        ).double()
        for p, prev in zip(self.params, self.original):
            p.copy_(prev)
        for left, right in self.buffers:
            left.copy_(right)
        return torch.stack([delta.norm(), delta.dot(self.total)])

    @torch.no_grad()
    def full(self):
        pieces = self.total.split([p.numel() for p in self.params])
        for p, piece in zip(self.params, pieces):
            p.grad = piece.reshape_as(p).to(p)
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        return self.measure()


def main():
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        3.8 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    rows = f.p4.load_records("train")
    ids = sorted(rows.beatmap_id.unique().tolist())
    table = f.pairs(rows, {i: j for j, i in enumerate(ids)})
    for s in range(3):
        print("Start", s, flush=True)
        ref = job.read(f.OUT / f"full_{s}.json")
        ctx = f.base.prepare(s)
        model, opt, start = job.load_start(ctx, f.DEVICE)
        model.train()
        plan = f.sample.layout(rows, s, 4, 6)
        if (
            start["checkpoint"] != ref["source"]["checkpoint"]
            or ref["source"]["plan"] != f.train.plan_digest(plan)
            or ref["script"] != f.train.digest(f.__file__)
        ):
            raise ValueError("Source mismatch")
        total, stats = f.full_gradient(model, ctx[0], ids, table)
        np.testing.assert_allclose(stats["grad_norm"], ref["grad_norm"], rtol=0.002)
        probe = Probe(model, opt, total)
        control = probe.full().tolist()
        cap = f.sample.Capture(model)
        data, norms = [], []
        for item in plan:
            _, norm = f.train.train_step(model, cap, ctx[0], item, f.DEVICE, f.FRAMES)
            norms.append(norm)
            data.append(probe.measure())
        np.testing.assert_allclose(norms, ref["l2"], rtol=0.002, atol=0.0005)
        np.testing.assert_allclose(probe.full().tolist(), control, rtol=1e-6)
        if f.rf.old.state_digest(model) != start["start"]:
            raise ValueError("Weights changed")
        length, change = torch.stack(data).cpu().numpy().T
        out = dict(
            source=start,
            full=stats,
            plan=ref["source"]["plan"],
            script=f.train.digest(__file__),
            control=control,
            update_norm=length.tolist(),
            directional_change=change.tolist(),
            mean_norm=float(length.mean()),
            uphill=float(np.mean(change > 0)),
            mean_change=float(change.mean()),
        )
        f.train.dump(f.OUT / f"adam_{s}.json", out)
        print("Complete", s, out["uphill"], out["mean_change"], control, flush=True)
    print("Done", flush=True)


if __name__ == "__main__":
    main()
