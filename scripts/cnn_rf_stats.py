"""Compute A20 normalization once over valid frames of unique P4 training charts."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_data as data, cnn_history_train as train  # noqa: E402
from dcr.cnn_history_eval import development_rows  # noqa: E402

STATS = data.RUN_DIR / "rf15" / "raw_stats.json"


def compute():
    rows = development_rows(with_train=True)
    ids = sorted(map(int, rows.loc[rows.split == "train", "beatmap_id"].unique()))
    if len(ids) != 10993 or set(ids).intersection(rows.loc[rows.split == "val", "beatmap_id"]):
        raise ValueError("Unexpected training charts")
    cache = data.ChartCache(data.CACHE_DIR)
    split = train.digest(data.SPLIT)
    if cache.index["split_sha256"] != split:
        raise ValueError("Split mismatch")
    n = sum(cache.frames[i] for i in ids)
    total, sq = np.zeros(20), np.zeros(20)
    for group in train.groups(ids, cache.frames, 180000):
        # ChartCache right-pads all raw channels with zero.
        x = cache.batch(group)[0].numpy()
        total += x.sum(axis=(0, 2), dtype=np.float64)
        sq += np.einsum("bct,bct->c", x, x, dtype=np.float64)
    mean = total / n
    std = np.maximum(np.sqrt(np.maximum(sq/n - mean**2, 0)), 1e-6)
    if not np.isfinite(std).all() or not np.isfinite(mean).all():
        raise ValueError("Invalid raw channel statistics")
    STATS.parent.mkdir(parents=True, exist_ok=True)
    train.dump(STATS, dict(mean=mean.tolist(), std=std.tolist(), charts=len(ids), frames=n,
                           channels=list(data._SPEC.names), split_sha256=split,
                           cache_sha256=train.digest(data.CACHE_DIR / "index.json")))
    print(STATS, len(ids), n, train.digest(STATS))


if __name__ == "__main__":
    compute()
