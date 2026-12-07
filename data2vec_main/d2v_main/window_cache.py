"""Reader / writer for precomputed level-1 window vectors (plan B, Stage 0).

Stage 0 runs the frozen a20d window encoder over every window of every chart and
stores one 512-d vector per (chart, 16 s window).  Stage 1 (the B0 pilot) then
trains only the level-2 cross-window Transformer, so it needs no piano-roll data
and no GPU encoder.

On-disk layout: one parquet per split with exactly max_windows rows per chart
(window_idx = 0 .. max_windows-1, zero-padded beyond n_windows), so the vectors
of a split are a contiguous (N * max_windows, dim) block and can be reshaped
without any join.

    beatmap_id  int64     chart id
    window_idx  int16     0 .. max_windows-1
    n_windows   int16     number of 16 s windows actually encoded (>= 1)
    n_windows_all int16   windows the chart has before the max_windows cap
    n_frames    int32     100 Hz frames in the chart (0 = unparseable)
    frames_used int32     frames covered by the used windows
    window_valid int8     1 if the window has >= 1 valid frame
    h           fixed_size_list<float32, dim>[max_windows]  window vector
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

COLUMNS = ["beatmap_id", "window_idx", "n_windows", "n_windows_all",
           "n_frames", "frames_used", "window_valid", "h"]


def write_window_vectors(path: Path, ids, h: np.ndarray, wvalid, n_windows,
                         n_windows_all, n_frames, frames_used, dim: int,
                         meta: dict | None = None,
                         compression: str = "zstd") -> None:
    """Write one split.  h is (N, max_windows, dim) float32, ids is (N,)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(ids, dtype=np.int64)
    n = len(ids)
    mw = int(h.shape[1])
    if h.shape != (n, mw, int(dim)):
        raise ValueError("h shape %s != (%d, %d, %d)" % (tuple(h.shape), n, mw, dim))
    flat = np.ascontiguousarray(h.reshape(-1, int(dim)), dtype=np.float32)
    h_col = pa.FixedSizeListArray.from_arrays(
        pa.array(flat.reshape(-1), type=pa.float32()), list_size=int(dim))
    table = pa.table({
        "beatmap_id": pa.array(np.repeat(ids, mw), type=pa.int64()),
        "window_idx": pa.array(np.tile(np.arange(mw, dtype=np.int16), n)),
        "n_windows": pa.array(np.repeat(np.asarray(n_windows, np.int16), mw)),
        "n_windows_all": pa.array(np.repeat(np.asarray(n_windows_all, np.int16), mw)),
        "n_frames": pa.array(np.repeat(np.asarray(n_frames, np.int32), mw)),
        "frames_used": pa.array(np.repeat(np.asarray(frames_used, np.int32), mw)),
        "window_valid": pa.array(
            np.asarray(wvalid, np.int8).reshape(-1)),
        "h": h_col,
    })
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression=compression)
    tmp.replace(path)
    if meta is not None:
        path.with_suffix(".json").write_text(
            json.dumps(meta, indent=1, ensure_ascii=False) + "\n")


class WindowVectorStore:
    """chart_id -> (h (n, dim) float32, valid (n,) bool, n_frames, frames_used)."""

    def __init__(self, h: np.ndarray, ids: np.ndarray, valid: np.ndarray,
                 n_windows: np.ndarray, n_windows_all: np.ndarray,
                 n_frames: np.ndarray, frames_used: np.ndarray,
                 max_windows: int, dim: int):
        self.h = h
        self.valid = valid
        self.max_windows = int(max_windows)
        self.dim = int(dim)
        self.n_windows = n_windows
        self.n_windows_all = n_windows_all
        self.n_frames = n_frames
        self.frames_used = frames_used
        self.row = {int(b): i for i, b in enumerate(ids.tolist())}

    @classmethod
    def load(cls, paths, dim: int, max_windows: int = 24) -> "WindowVectorStore":
        paths = [Path(p) for p in paths]
        if not paths:
            raise ValueError("no window-vector parquet given")
        H, ID, VA, NW, NWA, NF, FU = [], [], [], [], [], [], []
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
            table = pq.read_table(path, columns=COLUMNS)
            ids = table["beatmap_id"].to_numpy()
            n = len(ids) // int(max_windows)
            if len(ids) % int(max_windows):
                raise ValueError("%s: rows %d not a multiple of %d"
                                 % (path, len(ids), max_windows))
            chunk = table["h"].combine_chunks()
            flat = chunk.flatten().to_numpy(zero_copy_only=False)
            if flat.size != n * int(max_windows) * int(dim):
                raise ValueError("%s: h block has %d floats, expected %d"
                                 % (path, flat.size, n * int(max_windows) * int(dim)))
            H.append(flat.reshape(n, int(max_windows), int(dim)))
            ID.append(ids[::int(max_windows)])
            VA.append(table["window_valid"].to_numpy().astype(bool)
                      .reshape(n, int(max_windows)))
            NW.append(table["n_windows"].to_numpy()[::int(max_windows)])
            NWA.append(table["n_windows_all"].to_numpy()[::int(max_windows)])
            NF.append(table["n_frames"].to_numpy()[::int(max_windows)])
            FU.append(table["frames_used"].to_numpy()[::int(max_windows)])
        h = np.concatenate(H, 0).astype(np.float32, copy=False)
        ids = np.concatenate(ID, 0)
        if len(np.unique(ids)) != len(ids):
            raise ValueError("duplicate beatmap_id across window-vector files")
        return cls(h, ids, np.concatenate(VA, 0),
                   np.concatenate(NW, 0), np.concatenate(NWA, 0),
                   np.concatenate(NF, 0), np.concatenate(FU, 0),
                   max_windows, dim)

    def __len__(self) -> int:
        return len(self.row)

    def __contains__(self, chart_id) -> bool:
        return int(chart_id) in self.row

    def get(self, chart_id):
        """Return (h (n, dim), valid (n,), n_frames, frames_used)."""
        i = self.row[int(chart_id)]
        n = max(1, min(int(self.n_windows[i]), self.max_windows))
        return self.h[i, :n], self.valid[i, :n], int(self.n_frames[i]), int(self.frames_used[i])

    def coverage_row(self, chart_id) -> dict:
        i = self.row[int(chart_id)]
        n = max(1, min(int(self.n_windows[i]), self.max_windows))
        nf = int(self.n_frames[i])
        used = int(self.frames_used[i])
        return {"beatmap_id": int(chart_id), "n_frames": nf,
                "n_windows_all": int(self.n_windows_all[i]),
                "n_windows_used": n, "frames_used": used, "frames_total": nf,
                "coverage": float(used / nf) if nf else 0.0}