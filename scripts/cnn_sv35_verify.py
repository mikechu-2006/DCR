"""Verify archived endpoint chains locally and repeat full-test scoring from logits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_train as job  # noqa: E402
from dcr import cnn_p4 as p4  # noqa: E402

BASE = job.OUTPUT


@torch.inference_mode()
def verify_model(model, cfg, folder):
    state, row = job.rf.load_checkpoint(folder, cfg)
    model.load_state_dict(state)
    model.eval()
    if model.local.conv1.weight[:, 12:].count_nonzero():
        raise ValueError(f"Disabled features updated at {folder}")
    if not all(t.isfinite().all() for t in state.values()):
        raise ValueError(f"Invalid weights at {folder}")
    x = torch.randn((2, 20, 320), generator=torch.Generator().manual_seed(35))
    z, p, n = torch.tensor([1., -.25]), torch.ones(2, 160), torch.tensor([320, 320])
    d, info = model(x, z, p, n, return_details=True)
    x[:, 17:19].mul_(-100.)
    other, altered = model(x, z, p, n, return_details=True)
    if not torch.equal(d, other) or not torch.equal(info["r"], altered["r"]):
        raise ValueError(f"Unexpected SV dependency at {folder}")
    plain = model(x, z*0, p, n)
    torch.testing.assert_close(d, plain + model.od_slope * z)
    if row["probes"][-1]["step"] != cfg["steps"] or row["probes"][-1]["views"] != cfg["views"]:
        raise ValueError(f"Incomplete endpoint at {folder}")
    if cfg["stage"] == "joint":
        if abs(row["probes"][0]["loss"] - cfg["warm_loss"]) > 1e-6:
            raise ValueError(f"Warm start mismatch at {folder}")
    return row


def verify(complete, seeds):
    test = p4.evaluation("test")
    lengths = p4.ChartCache().frames
    rows = []
    for seed in seeds:
        ctx = job.prepare(seed)
        for arm in ("S", *job.ARMS):
            d = BASE / str(seed) / arm
            for stage in (["warm"] if arm in job.rf.TAILS else []) + (["joint"] if arm != "S" else []):
                folder = d / "warm" if stage == "warm" else d
                if not complete and not (folder / ("result.json" if stage == "warm" else "test_meta.json")).exists():
                    continue
                model, cfg = job.initialize(ctx, arm, stage)
                row = verify_model(model, cfg, folder)
                val = pd.read_csv(folder / "val_scores.csv", float_precision="round_trip",
                                  index_col="beatmap_id").score.to_dict()
                check = ctx[1].evaluate(val)
                np.testing.assert_allclose(check["nll"], row["validation"]["nll"], atol=1e-10, rtol=0)
                alpha = model.od_slope.item()
                entry = dict(seed=seed, arm=arm, stage=stage, views=cfg["views"], alpha=alpha,
                             validation=check["nll"], train_probe=row["probes"][-1]["loss"],
                             sha256=row["checkpoint_sha256"])
                if stage == "joint":
                    path = folder / "test_scores.csv"
                    meta = json.loads((folder / "test_meta.json").read_text())
                    df = pd.read_csv(path, float_precision="round_trip", index_col="beatmap_id")
                    if (meta["test_scores_sha256"] != job.train.digest(path) or
                            meta["checkpoint_sha256"] != row["checkpoint_sha256"] or
                            meta["od_slope"] != alpha or len(df) != len(test.ids) or
                            df.n_frames.tolist() != [lengths[i] for i in df.index]):
                        raise ValueError(f"Test trace mismatch at {folder}")
                    value = test.vector(df.score.to_dict())
                    logit = check["beta"] * (value[test.ib] - value[test.ia])
                    # Compute the two possible losses separately, splitting true ties 50:50.
                    loss = np.where(test.y == 1, np.logaddexp(0, -logit),
                                    np.where(test.y == 0, np.logaddexp(0, logit),
                                             (np.logaddexp(0, -logit) + np.logaddexp(0, logit))/2))
                    entry.update(nll=np.average(loss, weights=test.weight),
                                 accuracy=np.average((np.sign(logit)+1)/2 == test.y, weights=test.weight))
                rows.append(entry)
                print(seed, arm, stage, {k: round(v, 6) for k, v in entry.items() if isinstance(v, float)})
    if complete:
        audit = pd.DataFrame(rows)
        summary = pd.read_csv(BASE / "analysis/seeds.csv").query("mode == 'full' and group == 'all'")
        joint = audit.query("stage == 'joint'").merge(summary, on=["arm", "seed"], validate="1:1")
        if len(joint) != 15 or len(audit) != 27:
            raise ValueError("Expected 12 warm and 15 joint endpoints")
        np.testing.assert_allclose(joint.nll_x, joint.nll_y, atol=1e-10, rtol=0)
        audit.to_csv(BASE / "analysis/verified.csv", index=False)
        print(joint.groupby("arm")[["validation", "nll_x", "accuracy", "alpha"]].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(3), default=range(3))
    args = parser.parse_args()
    verify(not args.partial, args.seeds)
