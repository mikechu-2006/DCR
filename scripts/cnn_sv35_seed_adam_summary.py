"""Audit saved AdamW states and summarize virtual one-step directional changes."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_adam as adam, cnn_sv35_seed_step as step  # noqa: E402

f, job = adam.f, adam.job


def summarize(seed):
    ctx = f.base.prepare(seed)
    model, opt, start = job.load_start(ctx, "cpu")
    ref = job.read(f.OUT / f"full_{seed}.json")
    data = job.read(f.OUT / f"adam_{seed}.json")
    if (
        data["source"] != start
        or data["script"] != f.train.digest(adam.__file__)
        or data["plan"] != ref["source"]["plan"]
        or ref["script"] != f.train.digest(f.__file__)
    ):
        raise ValueError("Adam and gradient probes differ")
    params = {p for p in model.parameters() if p.requires_grad}
    if set(opt.state) != params or any(
        set(v) != {"exp_avg", "exp_avg_sq", "step"} for v in opt.state.values()
    ):
        raise ValueError("Unexpected Adam state")
    probe = adam.Probe(model, opt, torch.ones(ref["parameters"], dtype=torch.float64))
    probe.full()
    if not all(torch.equal(u, v) for u, v in probe.buffers):
        raise ValueError("Optimizer buffers changed")
    if f.rf.old.state_digest(model) != start["start"]:
        raise ValueError("Parameters changed")
    norm, change = (np.asarray(data[k]) for k in ("update_norm", "directional_change"))
    if not (len(norm) == len(change) == len(ref["dot"]) == 128):
        raise ValueError("Incorrect batch count")
    np.testing.assert_allclose(
        [norm.mean(), change.mean(), np.mean(change > 0), data["full"]["grad_norm"]],
        [data["mean_norm"], data["mean_change"], data["uphill"], ref["grad_norm"]],
        rtol=0.002,
    )
    return dict(
        seed=seed,
        raw_up=int(np.sum(np.asarray(ref["dot"]) < 0)),
        adam_up=int(np.sum(change > 0)),
        mean_l2=norm.mean(),
        mean_change=change.mean(),
        mean_cosine=np.mean(change / norm / data["full"]["grad_norm"]),
        full_l2=data["control"][0],
        full_change=data["control"][1],
    )


def finite(seed):
    ref = job.read(f.OUT / f"adam_{seed}.json")
    data = job.read(f.OUT / f"step_{seed}.json")
    if (
        data["source"] != ref["source"]
        or data["script"] != f.train.digest(step.__file__)
        or set(data["results"]) != {"full_no_m", "sample", "full", "full_tenth"}
    ):
        raise ValueError("Wrong step probe")
    orig = data["stats"]["nll"]
    np.testing.assert_allclose(orig, ref["full"]["nll"], atol=1e-7)
    for arm, info in data["results"].items():
        np.testing.assert_allclose(info["nll"] - orig, info["change"], atol=1e-12)
        if arm == "sample":
            expected = ref["directional_change"][0]
        elif arm == "full_no_m":
            expected = None
        else:
            expected = ref["control"][1] * (0.1 if arm == "full_tenth" else 1)
        if expected is not None:
            np.testing.assert_allclose(info["projected"], expected, rtol=0.01, atol=1e-7)
        yield dict(seed=seed, arm=arm, **info)


if __name__ == "__main__":
    rows = pd.DataFrame([summarize(s) for s in range(3)])
    rows.to_csv(f.OUT / "adam.csv", index=False)
    print(rows.to_string(index=False))
    if all((f.OUT / f"step_{s}.json").exists() for s in range(3)):
        table = pd.DataFrame([r for s in range(3) for r in finite(s)])
        table.to_csv(f.OUT / "step.csv", index=False)
        print(table.to_string(index=False))
