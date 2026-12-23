"""Run the H60 seed study with a logically identical, locally reserialized P4 parent."""

from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_train as job  # noqa: E402

p4 = job.p4
h = p4.history


class RegeneratedCache(p4.ChartCache):
    """Bind a byte-identical shard archive to the regenerated logical split."""

    def __init__(self):
        digest = job.train.digest
        if (
            digest(h.SPLIT_INFO)
            != "8fe4ed7949d0a50049ac9a7186b993fadcc8fa3a175643f41072487dc084bdc8"
            or digest(h.SPLIT)
            != "ffb7dc9da3c3263b3f9130b49488143cf383d6e2c48287cdf77c398a475b70df"
            or digest(h.CACHE_DIR / "index.json")
            != "cbb9847793003b75b0768a883ebbb288d5514e4cd74d73965ddc4b1d73ec4805"
        ):
            raise ValueError("Unrecognized parent serialization")
        self._source = h.ChartCache(h.CACHE_DIR)
        index = self._source.index
        if (
            index["split_sha256"]
            != "48321b68071a1fab775b891c6270daffefe76499208ee8b88f1c8187708616b4"
            or index["manifest_sha256"] != digest(h.MANIFEST)
        ):
            raise ValueError("Wrong original cache")
        charts = p4.chart_table()
        checks = pd.read_csv(h.MANIFEST).set_index("beatmap_id").checksum
        if not charts.checksum.equals(checks.loc[charts.index]):
            raise ValueError("Wrong chart revisions")
        self.ids = charts.index.tolist()
        self.notes = {i: self._source.notes[i] for i in self.ids}
        self.frames = {i: self._source.frames[i] for i in self.ids}
        np.testing.assert_array_equal(list(self.notes.values()), charts.notes)


def main():
    mode = sys.argv.pop(1)
    if mode == "verify":
        cache = RegeneratedCache()
        for part in cache._source.index["shards"]:
            if job.train.digest(h.CACHE_DIR / part["file"]) != part["sha256"]:
                raise ValueError(f"Corrupt shard {part['file']}")
        if (
            p4.rows_hash(pd.read_parquet(h.SPLIT))
            != job.read(h.SPLIT_INFO)["rows_sha256"]
        ):
            raise ValueError("Reconstructed P4 contents differ")
        for split in ("train", "val"):
            print(split, len(p4.load_records(split)))
        with patch.object(p4, "ChartCache", RegeneratedCache):
            ctx = job.base.prepare(0)
            print(job.load_start(ctx, "cpu")[-1])
        return
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with patch.object(p4, "ChartCache", RegeneratedCache):
        if mode == "budget":
            job.main()
        elif mode == "factors":
            from scripts import cnn_sv35_seed_factors as factors

            factors.main()
        else:
            raise ValueError(mode)


if __name__ == "__main__":
    main()
