"""Training-only frame moments for the SV-free R60 bypass and OD readout."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_train as train, cnn_p4 as p4  # noqa: E402

OUTPUT = p4.RUN_DIR / "length"
STATS = OUTPUT / "stats.json"


def provenance():
    names = list(p4.history._SPEC.names)
    if names[17:19] != ["sv", "sv_change"]:
        raise ValueError("Unexpected SV slots")
    return dict(channels=names, cache_sha256=train.digest(p4.history.CACHE_DIR / "index.json"),
                protocol_sha256=train.digest(p4.SPLIT_INFO), script_sha256=train.digest(__file__))


def compute():
    table = p4.chart_table().query("split == 'train'").sort_index()
    ids = table.index.tolist()
    if set(ids) != set(p4.load_records("train").beatmap_id) or not table.od.between(0, 10).all():
        raise ValueError("Unexpected training charts")
    cache = p4.ChartCache()
    n = sum(cache.frames[i] for i in ids)
    total, square = np.zeros(20), np.zeros(20)
    for group in train.groups(ids, cache.frames, 180000):
        x = cache.batch(group)[0].numpy()
        x[:, 17:19] = 0
        total += x.sum(axis=(0, 2), dtype=np.float64)
        square += np.einsum("bct,bct->c", x, x, dtype=np.float64)
    mu = total / n
    std = np.sqrt(np.maximum(square/n - mu**2, 0))
    std[17:19] = 1.
    if not (std > 0).all() or not np.isfinite(mu).all():
        raise ValueError("Invalid input statistics")
    od = table.od.to_numpy(np.float64)
    scaler = dict(mean=float(od.mean()), std=float(od.std()), charts=len(ids))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    train.dump(STATS, dict(**provenance(), mean=mu.tolist(), std=std.tolist(), scaler=scaler, frames=n))
    print(STATS, n, scaler, train.digest(STATS))


if __name__ == "__main__":
    compute()
