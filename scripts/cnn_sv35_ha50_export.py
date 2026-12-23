"""Export unlabeled H60 augmented 500k test scores after exact validation replay."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_length_probe as probe

p4, job, train = probe.p4, probe.job, probe.train
OUT = probe.OUT.parent / "ha50_link"


class NotesOnly:
    def __init__(self, directory, stats, charts):
        self.hash = train.digest(directory / "index.json")
        if self.hash != stats["cache_sha256"]:
            raise ValueError("Wrong input cache")
        self.inputs = p4.history.ChartCache(directory)
        np.testing.assert_array_equal([self.inputs.notes[i] for i in charts.index], charts.notes)
        self.frames = {i: self.inputs.frames[i] for i in charts.index}

    def batch(self, ids):
        if any(i not in self.frames for i in ids):
            raise ValueError("Out of cohort")
        x, _, p, n = self.inputs.batch(ids)
        x[:, 12:].zero_()
        return x, None, p.float(), n


@torch.inference_mode()
def export(seed, cache, inputs, archive, test_ids):
    net, _, ids, folder, files, cfg = probe.load(seed, archive)
    net.to(job.DEVICE)
    val = job.rf.predict(net, inputs, ids["val"], job.DEVICE)
    ref = pd.read_csv(folder / "val_scores.csv", float_precision="round_trip")
    np.testing.assert_array_equal(ref.beatmap_id, ids["val"])
    np.testing.assert_array_equal(ref.n_frames, [cache.frames[i] for i in ids["val"]])
    np.testing.assert_array_equal(ref.score, [val[i] for i in ids["val"]])
    print("Exact validation replay", seed, len(ref), flush=True)
    scores = job.rf.predict(net, inputs, test_ids, job.DEVICE)
    if set(test_ids) != scores.keys() or not np.isfinite(list(scores.values())).all():
        raise ValueError("Invalid test coverage")
    frame = pd.DataFrame([(i, scores[i], cache.frames[i]) for i in test_ids],
                         columns=["beatmap_id", "score", "n_frames"])
    out = OUT / str(seed)
    out.mkdir(exist_ok=True, parents=True)
    dest = out / "test_scores.csv"
    train.save_file(dest, lambda tmp: frame.to_csv(tmp, index=False))
    meta = dict(seed=seed, protocol=p4.PROTOCOL, charts=len(test_ids), val_exact=len(val),
                total_views=cfg["total_views"], state=job.rf.old.state_digest(net.cpu()),
                cache_sha256=cache.hash, script=train.digest(__file__), files=files,
                test_sha256=train.digest(dest), runtime=job.runtime())
    train.dump(out / "test_meta.json", meta)
    print("Verified", seed, len(scores), meta["test_sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=p4.history.CACHE_DIR)
    parser.add_argument("--archive", type=Path, default=Path("events.npz"))
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1., 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    charts = p4.chart_table()
    stats = job.read(probe.ext.base.moments.STATS)
    scaler = stats["scaler"]
    od = ((charts.od - scaler["mean"]) / scaler["std"]).astype(np.float32).to_dict()
    cache = NotesOnly(args.cache, stats, charts)
    inputs = job.rf.old.Inputs(cache, od)
    test_ids = sorted(charts.index[charts.split.eq("test")])
    with job.lock(OUT):
        for seed in range(3):
            export(seed, cache, inputs, args.archive, test_ids)


if __name__ == "__main__":
    main()
