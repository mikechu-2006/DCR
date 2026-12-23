"""Score the unmodified SV35 test inputs after exact validation replay, without outcome tables."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_combo92_train as run  # noqa: E402

exp, train, job = run.exp, run.train, run.job
MASS = exp.p4.RUN_DIR / "blur/mass.npz"
MASS_SHA = "740afca298428e51edf4814aa10a2d4bc73aa4dc7c31a0d3700aebfa777e6501"


class Heldout(exp.Notes):
    def __init__(self, charts):
        super().__init__()
        if train.digest(MASS) != MASS_SHA:
            raise ValueError("Wrong heldout pooling weights")
        with np.load(MASS, allow_pickle=False) as data:
            ids, offsets, counts = data["ids"], data["offsets"], data["counts"]
        np.testing.assert_array_equal(ids, charts.index[charts.split != "train"])
        self.mass = {
            key: counts[a:b].astype(np.float32) * 0.5
            for key, a, b in zip(ids, offsets[:-1], offsets[1:], strict=True)
        }
        for key, row in self.mass.items():
            assert len(row) == (self.frames[key] + 1) // 2 and row.sum() == charts.at[key, "notes"]

    def batch(self, ids):
        x, z, p, lengths = super().batch(ids)
        p.zero_()
        for j, key in enumerate(ids):
            row = torch.from_numpy(self.mass[key])
            p[j, : len(row)] = row
        return x, z, p, lengths


def folder(arm):
    return (run.pool.ROOT / "A" if arm == "old" else run.ROOT / arm) / "A" / str(run.SEED) / "joint"


@torch.inference_mode()
def score(arms):
    table = exp.p4.chart_table().sort_index()
    stat = job.read(exp.base.moments.STATS)
    od = ((table.od - stat["scaler"]["mean"]) / stat["scaler"]["std"]).astype(np.float32).to_dict()
    cache = job.rf.old.Inputs(Heldout(table), od)
    for arm in arms:
        src = folder(arm)
        result = job.read(src / "result.json")
        cfg = result["config"]
        assert job.check(src, cfg) and cfg["stats"] == train.digest(exp.base.moments.STATS)
        assert cfg["seed"] == run.SEED and cfg["arm"] == "H60" and cfg["stage"] == "joint"
        assert cfg["ln_half"] and not cfg["sigma_ms"] and cfg["scale"] == 0.4 and cfg["power"] == 2
        assert cfg["objective"] == ("fixed_noise_bt" if arm == "N015" else "bt")
        assert cfg.get("noise_floor", 0) == run.ARMS.get(arm, 0)
        ck = torch.load(src / "final.pt", map_location="cpu", weights_only=True)
        assert ck["config"] == cfg
        model = exp.base.NoSV("H60", run.SEED, stat)
        model.load_state_dict(ck["model"])
        assert job.rf.old.state_digest(model) == result["state"]
        model.cuda().eval()
        dest = run.ROOT / "predictions" / arm
        dest.mkdir(exist_ok=True, parents=True)
        for part in ("val", "test"):
            ids = table.index[table.split == part].tolist()
            scores = exp.predictions(model, cache, ids)
            assert (scores[:, 1] == 0).all()
            if part == "val":
                previous = pd.read_csv(src / "val_scores.csv", float_precision="round_trip").set_index(
                    "beatmap_id", verify_integrity=True
                )
                np.testing.assert_array_equal(scores[:, 0], previous.loc[ids, "score"])
                print(arm, "exact validation replay", len(ids), flush=True)
            else:
                out = dest / "test_scores.csv"
                frame = pd.DataFrame(
                    dict(beatmap_id=ids, score=scores[:, 0], n_frames=[cache.frames[i] for i in ids])
                )
                train.save_file(out, lambda p: frame.to_csv(p, index=False))
                train.dump(
                    dest / "meta.json",
                    dict(
                        arm=arm,
                        checkpoint=result["files"]["final.pt"],
                        val=result["files"]["val_scores.csv"],
                        test=train.digest(out),
                        mass=MASS_SHA,
                        charts=len(ids),
                        source=train.digest(__file__),
                        runtime=job.runtime(),
                    ),
                )
                print(arm, "test inputs", len(ids), flush=True)
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=["old", *run.ARMS])
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    score(parser.parse_args().arms)
