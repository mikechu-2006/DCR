"""Recheck the 300k state, optimizer and paired gradient sample for all three M runs."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_grad as grad  # noqa:E402

job, run = grad.job, grad.run


def audit(seed, hard, soft, key):
    ctx = job.base.prepare(seed)
    folder = run.ROOT / str(seed) / "soft"
    model, report = grad.load_model(ctx, folder, key)
    cfg = report["config"]
    last = torch.load(
        folder / "full" / "latest.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(last["model"])
    opt = job.train.optimizer_for(model, "joint")
    groups = [(g["base_lr"], g["weight_decay"]) for g in opt.param_groups]
    opt.load_state_dict(last["optimizer"])
    if (
        last["step"] != cfg["steps"]
        or last["config"] != cfg
        or job.rf.old.state_digest(model) != report["state"]
        or set(opt.state) != set(p for p in model.parameters() if p.requires_grad)
        or {int(x["step"].item()) for x in opt.state.values()} != {cfg["steps"]}
        or groups != [(g["base_lr"], g["weight_decay"]) for g in opt.param_groups]
        or any(abs(g["lr"] - g["base_lr"] * 0.1) > 1e-13 for g in opt.param_groups)
    ):
        raise ValueError("Unexpected Soft AdamW state")
    obj = job.read(folder / "grad" / "result.json")
    expected = dict(
        seed=seed,
        state=report["state"],
        checkpoint=report["files"]["final.pt"],
        teacher=key,
        script=job.train.digest(grad.__file__),
        protocol=cfg["protocol"],
        parameters=cfg["parameters"],
        max_frames=job.rf.MAX_FRAMES,
        probe_seed=grad.PROBE_SEED,
        batches=len(hard),
        groups=4,
        cap=6,
        pairs=sum(len(t[1]) for t in hard),
        hard_plan=job.train.plan_digest(hard),
        soft_plan=job.train.plan_digest(soft),
    )
    if obj["source"] != expected:
        raise ValueError("Unmatched parameter gradient probe")
    values = obj["stats"]
    for field in ("variance", "clipped_variance"):
        np.testing.assert_allclose(
            values["soft"][field] / values["hard"][field],
            values["soft_over_hard"][field],
            rtol=1e-12,
        )
    return dict(
        seed=seed,
        replays=len(obj["replay_batches"]),
        retries=len(obj["oom_retries"]),
        **{
            f"{mode}_{metric}": value
            for mode, stats in values.items()
            for metric, value in stats.items()
        },
    )


def main():
    scores, core, key = run.targets()
    hard, soft = grad.probe_plan(scores, core)
    df = pd.DataFrame([audit(s, hard, soft, key) for s in range(3)])
    out = run.ROOT / "summary_full"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "gradients.csv", index=False)
    print(
        df[
            [
                "seed",
                "hard_variance",
                "soft_variance",
                "soft_over_hard_variance",
                "soft_over_hard_clipped_variance",
                "hard_clip_rate",
                "soft_clip_rate",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
