"""Export validation chart groups without player records or original chart files."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_data as data  # noqa: E402
from dcr.cnn_history_train import digest, save_file  # noqa: E402
from scripts.cnn_context_summary import (  # noqa: E402
    development_rows, group_masks, validation_features, validation_set,
)


def main():
    val = validation_set(development_rows())
    cache = data.ChartCache(data.CACHE_DIR)
    if cache.index["split_sha256"] != digest(data.SPLIT):
        raise ValueError("Expected the P4 chart cache")
    checksums = pd.read_csv(data.MANIFEST).set_index("beatmap_id", verify_integrity=True).checksum
    table = pd.DataFrame(index=pd.Index(val.ids, name="beatmap_id"))
    table["checksum"] = checksums.loc[val.ids]
    table["n_frames"] = [cache.frames[i] for i in val.ids]
    lengths = table.n_frames.to_numpy()
    nps, families = validation_features(val, lengths)
    if families is None:
        raise FileNotFoundError("Expected the pinned beatmap_meta_full.csv")
    table["nps"] = nps
    table.insert(0, "beatmapset_id", families)
    out = data.RUN_DIR / "val_features.csv"
    save_file(out, lambda path: table.to_csv(path))
    print(out, digest(out))
    print({k: int(m.sum()) for k, m in group_masks(val, lengths, nps).items()})


if __name__ == "__main__":
    main()
