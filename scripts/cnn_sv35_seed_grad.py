"""Measure stochastic gradients at frozen H60 weights, no optimizer update or validation scoring."""

import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_train as base, cnn_sv35_seed_sampling as sampling  # noqa:E402

train, rf, p4 = base.train, base.rf, base.p4
OUT = p4.RUN_DIR / "seeds" / "gradient"
STEPS = 128
LAYOUTS = ((4, 6), (8, 3), (12, 2))


def layout(rows, seed, ng, k):
    sizes, charts, loss = sampling._rows(rows)
    tri = {n: np.triu_indices(n, 1) for n in range(2, k + 1)}
    return [
        sampling._batch(charts, loss, ids, tri)[0]
        for _, ids in sampling.draws(
            sizes, seed + 4000, STEPS, groups=ng, cap=k, balance=False, rotate=False
        )
    ]


def stats(gram):
    """G G^T suffices for both the raw and clipped covariance traces."""
    if gram.shape[0] != gram.shape[1] or not np.isfinite(gram).all():
        raise ValueError("Invalid gradient Gram matrix")
    d = np.maximum(0, gram.diagonal())
    n = len(d)
    norm = np.sqrt(d)

    def trace(mat):
        return float((np.trace(mat) - mat.sum() / n) / (n - 1))

    w = np.minimum(1.0, 1.0 / (norm + 1e-6))
    clipped = gram * w[:, None] * w[None, :]
    return dict(
        batches=n,
        clip_rate=float(np.mean(norm > 1.0)),
        mean_scale=float(w.mean()),
        median=float(np.median(norm)),
        p90=float(np.quantile(norm, 0.90)),
        variance=trace(gram),
        clipped_variance=trace(clipped),
        rms=float(np.sqrt(d.mean())),
    )


class Capture:
    def __init__(self, model):
        self.model = model

    def zero_grad(self, set_to_none):
        self.model.zero_grad(set_to_none=set_to_none)

    def step(self):
        pass


def measure(model, cache, plan, device):
    matrix = []
    opt = Capture(model)
    for item in plan:
        _, norm = train.train_step(model, opt, cache, item, device, 135000)
        # The trainer clips by the global Euclidean norm and returns its original value.
        g = torch.cat(
            [
                p.grad.detach().flatten()
                for p in model.parameters()
                if p.grad is not None
            ]
        )
        g.mul_(max(1.0, norm + 1e-6))
        if not np.isclose(g.norm().item(), norm, atol=1e-5, rtol=5e-5):
            raise ValueError("Incorrect unclipped gradient norm")
        matrix.append(g.cpu())
    g = torch.stack(matrix).double()
    gram = (g @ g.T).numpy()
    pooled = {}
    for acc in (1, 2, 4, 8):
        n = len(matrix) // acc
        pooled[str(acc)] = stats(gram.reshape(n, acc, n, acc).mean((1, 3)))
    return pooled


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(
        3.8 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    rows = p4.load_records("train")
    device = torch.device("cuda")
    for s in range(3):
        ctx = base.prepare(s)
        model, cfg = base.initialize(ctx, "H60", "joint")
        state, row = rf.load_checkpoint(base.OUTPUT / str(s) / "H60", cfg)
        model.load_state_dict(state)
        model.to(device).train()
        fingerprint = rf.old.state_digest(model)
        for ng, k in LAYOUTS:
            path = OUT / f"{s}_{ng}x{k}.json"
            plan = layout(rows, s, ng, k)
            source = dict(
                checkpoint=row["checkpoint_sha256"],
                script=train.digest(__file__),
                sampler=train.digest(sampling.__file__),
                plan=train.plan_digest(plan),
                seed=s,
                groups=ng,
                cap=k,
                pairs=sum(len(r[1]) for r in plan),
                charts=sum(len(r[0]) for r in plan),
            )
            if path.exists():
                import json

                if json.loads(path.read_text())["source"] != source:
                    raise ValueError("Unmatched previous result")
                continue
            result = measure(model, ctx[0], plan, device)
            if fingerprint != rf.old.state_digest(model):
                raise ValueError("Frozen model changed")
            train.dump(
                path,
                dict(
                    source=source,
                    stats=result,
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                ),
            )
            print(path.name, result["1"], flush=True)
    print("Done", flush=True)


if __name__ == "__main__":
    main()
