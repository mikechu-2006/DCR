"""Aggregate-only preflight for the 2025-08-07 BeatMapCurveShapes dump."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

try:
    import orjson as decoder
except ImportError:
    decoder = json

SHA256 = "0e303f467f945f0bc0cf5d5a5331ed1846500e08343844d0c4dc92555662a682"


def blocks(stream):
    # The pinned JSON is a single line. Break its flat Scores array only at
    # object boundaries. Do not deserialize or export player profile fields.
    head = bytearray()
    while True:
        chunk = stream.read(1 << 20)
        if not chunk:
            raise ValueError("No Scores array")
        offset = len(head)
        head.extend(chunk)
        pos = head.find(b'"Scores": [', max(0, offset - 16))
        if pos >= 0:
            break
    # The snapshot uses separate Maps, Players and Scores arrays.
    maps = decoder.loads(head[len(b'{"Maps": ') : head.index(b'], "Players": [') + 1])
    end = pos + len(b'"Scores": [')
    tail = bytes(head[end:])
    del head
    yield maps
    while chunk := stream.read(1 << 20):
        batch = tail + chunk
        i = batch.rfind(b"}, {")
        if i == -1:
            tail = batch
            continue
        yield decoder.loads(b"[" + batch[: i + 1] + b"]")
        tail = batch[i + 3 :]
    yield decoder.loads(b"[" + tail[: tail.rindex(b"]") + 1])


def main(path, *, midpoint=False):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            digest.update(buf)
    if digest.hexdigest() != SHA256:
        raise ValueError("Different snapshot. Recheck schema before running.")
    with zipfile.ZipFile(path) as z, z.open(z.infolist()[0]) as f:
        records = blocks(f)
        maps = next(records)
        boards = {m["Id"]: m for m in maps if m["ModeName"] == "Standard"}
        index = {bid: i for i, bid in enumerate(boards)}
        families = np.array([m["Hash"].lower() for m in boards.values()])
        songs = np.array([m["SongId"] for m in boards.values()])
        print(
            "standard song ids",
            len(np.unique(songs)),
            "song-hash tuples",
            len(set(zip(songs, families))),
        )
        print(
            "maps",
            len(maps),
            "standard",
            len(index),
            "families",
            len(set(families)),
            "predicted_acc_available",
            sum(0 < m.get("PredictedAcc", 0) < 1 for m in boards.values()),
            flush=True,
        )
        if len(index) > 65535:
            raise ValueError("Board index exceeds uint16")
        mods = Counter()
        players = {}
        raw = 0
        groups = []
        # u, b, t encode a local account number, a board and a UTC timestamp.
        dtype = [("u", "u4"), ("b", "u2"), ("t", "i8"), ("acc", "f8")]
        for rows in records:
            raw += len(rows)
            keep = []
            for s in rows:
                bid = s["LeaderboardId"]
                if bid not in index:
                    continue
                mod = s.get("Modifiers")
                mods[mod] += 1
                if mod != "":
                    continue
                acc, t, uid = s.get("Accuracy"), s.get("Timepost"), s.get("PlayerId")
                if not (acc and 0 < acc <= 1 and t and t > 0 and uid):
                    continue
                u = players.setdefault(uid, len(players))
                keep.append((u, index[bid], t, acc))
            if keep:
                groups.append(np.array(keep, dtype=dtype))
    print(
        "scores",
        raw,
        "Standard",
        sum(mods.values()),
        "blank_mod",
        mods[""],
        "missing_mod",
        mods[None],
        "top mods",
        mods.most_common(8),
        flush=True,
    )
    a = np.concatenate(groups)
    del groups
    print(
        "no_mod_valid",
        len(a),
        "users",
        len(players),
        "boards",
        len(np.unique(a["b"])),
        "dates",
        [
            datetime.fromtimestamp(int(t), timezone.utc).date().isoformat()
            for t in (a["t"].min(), a["t"].max())
        ],
        flush=True,
    )
    # Sort by account, board, UTC period, then best accuracy.
    a["t"] //= 180 * 86400
    a.sort(order=["u", "b", "t", "acc"])
    same = (np.diff(a["u"]) == 0) & (np.diff(a["b"]) == 0)
    print("repeated_user_board_rows", int(same.sum()), flush=True)
    a = a[np.r_[~(same & (np.diff(a["t"]) == 0)), True]]
    report(a, families, "Before any split")
    # Size check only, no score comparisons or model fits. IDs are local
    # ordinals in file order. Replace hashes with deduplicated families
    # and freeze the final manifest after checking chart availability.
    rng = np.random.default_rng(27)

    def partition(n):
        ids = rng.permutation(n)
        return np.where(ids < int(0.7 * n), 0, np.where(ids < int(0.85 * n), 1, 2))

    _, inverse = np.unique(families, return_inverse=True)
    ufold = partition(len(players))[a["u"]]
    bfold = partition(len(set(families)))[inverse.reshape(-1)][a["b"]]
    for i, name in enumerate(["Train", "Validation", "Test"]):
        report(
            a[(ufold == i) & (bfold == i)],
            families,
            name,
            midpoint=midpoint and name == "Train",
        )


def midpoint_stats(acc, offsets):
    """Record-weighted training pairs. Quantiles use 1e-5 bins, cap share is exact."""
    sizes = np.diff(offsets)
    comparable = np.repeat(sizes >= 2, sizes)
    total = int(comparable.sum())
    if not total:
        return None
    # Each participating record has the same total endpoint weight.
    median_error = float(np.median(1 - acc[comparable]))
    if median_error <= 0:
        raise ValueError("A positive training-record median error is required")
    scale = 100_000
    hist = np.zeros(scale + 1)
    # First change the reference error alone, then also change the coefficient.
    caps = np.array([0.035, median_error, median_error]) * (
        1 / np.array([0.6, 0.6, 0.4])
    ) ** (1 / 0.7)
    capped = np.zeros_like(caps)
    for n in np.unique(sizes[sizes >= 2]):
        starts = offsets[:-1][sizes == n]
        i, j = np.triu_indices(n, 1)
        weight = 2 / (n - 1)
        step = max(1, 1_000_000 // len(i))
        for k in range(0, len(starts), step):
            err = 1 - acc[starts[k : k + step, None] + np.arange(n)]
            g = np.sqrt(err[:, i] * err[:, j]).ravel()
            hist += weight * np.bincount((g * scale).astype(int), minlength=scale + 1)
            for slot, cap in enumerate(caps):
                capped[slot] += weight * np.count_nonzero(g >= cap)
    np.testing.assert_allclose(hist.sum(), total)
    p = np.array([0.10, 0.50, 0.90])
    q = np.searchsorted(hist.cumsum(), total * p) / scale
    return {
        "record_median_error": median_error,
        "g_p10_p50_p90": q.tolist(),
        "mania_upper_cap_weight": float(capped[0] / total),
        "record_median_0.6_upper_cap_weight": float(capped[1] / total),
        "record_median_0.4_upper_cap_weight": float(capped[2] / total),
    }


def report(a, families, name, *, midpoint=False):
    print(name, flush=True)
    if not len(a):
        return
    a.sort(order=["u", "t", "b"])
    offsets = np.r_[
        0, np.flatnonzero((np.diff(a["u"]) != 0) | (np.diff(a["t"]) != 0)) + 1, len(a)
    ]
    ns = np.diff(offsets)
    if midpoint:
        print("train midpoint", midpoint_stats(a["acc"], offsets))
    compare = a[np.repeat(ns >= 2, ns)]
    boards_used = np.unique(compare["b"])
    print(
        "180d records",
        len(a),
        "comparable users",
        len(np.unique(compare["u"])),
        "periods",
        int((ns >= 2).sum()),
        "records",
        len(compare),
        "boards",
        len(boards_used),
        "families",
        len(set(families[boards_used])),
        "pairs",
        int((ns * (ns - 1) // 2).sum()),
        "ties included",
    )
    if name == "Before any split" and len(compare):
        print(
            "observed quantiles",
            np.quantile(compare["acc"], [0.01, 0.1, 0.5, 0.9, 0.99]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    parser.add_argument(
        "--midpoint",
        action="store_true",
        help="Check MidF scaling on the provisional training split only",
    )
    args = parser.parse_args()
    main(args.dump, midpoint=args.midpoint)
