"""Check raw hash, encode Standard charts, freeze families and sample a pilot."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.beatsaber_charts import parse_chart
from dcr.beatsaber_pairs import prepare, load_pairs
from scripts.beatsaber_fetch import ROOT, catalog, entries, filename
from scripts.beatsaber_preflight import blocks

try:
    import orjson as decoder
except ImportError:
    decoder = json

CACHE = Path("data/processed/beatsaber")
DECODER_HASH = hashlib.sha256(Path("dcr/beatsaber_charts.py").read_bytes()).hexdigest()


def encode(task):
    h, targets = task
    folder = ROOT / h
    out = CACHE / DECODER_HASH[:12]

    def load(name):
        raw = (folder / name).read_bytes()
        sha.update(raw)
        return raw

    result = {}
    try:
        sha = hashlib.sha1()
        meta = json.loads(load("info.dat"))
        timing = None
        if "difficultyBeatmaps" in meta:
            timing = json.loads(load(filename(meta["audio"]["audioDataFilename"])))
        files = {}
        for mode, difficulty, name in entries(meta):
            load(name)
            if mode == "Standard" and difficulty in targets.values():
                files[difficulty] = name
        if sha.hexdigest() != h:
            raise ValueError("package hash mismatch")
    except (FileNotFoundError, KeyError, ValueError) as exc:
        return {
            b: {
                "unverified": True,
                "error": (
                    "missing file" if isinstance(exc, FileNotFoundError) else str(exc)
                ),
            }
            for b in targets
        }
    for b, difficulty in targets.items():
        path = out / f"{b}.npz"
        try:
            if not path.is_file():
                buf = (
                    (folder / files[difficulty])
                    .read_bytes()
                    .removeprefix(b"\xef\xbb\xbf")
                )
                chart = decoder.loads(buf)
                row = parse_chart(meta, chart, difficulty, timing)
                if row["unattached_chains"]:
                    raise ValueError("chain head lacks scoring block")
                if row["length"] <= 0 or row["events"].max() >= row["length"] // 2:
                    raise ValueError("bad length")
                with path.with_suffix(".tmp").open("wb") as f:
                    np.savez(f, **row)
                path.with_suffix(".tmp").replace(path)
            with np.load(path) as z:
                result[b] = {
                    k: int(z[k]) for k in ("length", "collisions", "cancellations")
                }
                result[b]["events"] = len(z["events"])
        except (KeyError, ValueError, IndexError, TypeError, OverflowError) as exc:
            result[b] = {"error": f"{type(exc).__name__}: {str(exc)[:100]}"}
    return result


def fingerprint(notes):
    """Horizontal mirror, color swap and global time shift invariant 4-grams.

    Pack 4 event codes and 3 rounded inter-event gaps into 56 bits. Use
    multiset counts with exact overlap verification after candidate retrieval.
    """
    if len(notes) < 4:
        raise ValueError("Need at least four notes for the copy check")
    variants = []
    for mirror in (False, True):
        t, x, y, c, d = notes.T.astype(float)
        if mirror:
            x, c, d = 3 - x, 1 - c, np.array([0, 1, 3, 2, 5, 4, 7, 6, 8])[d.astype(int)]
        code = (((x * 3 + y) * 2 + c) * 9 + d).astype(np.int64)
        idx = np.lexsort((code, t))
        code = code[idx]
        gap = np.clip(np.rint(np.diff(t[idx]) * 100), 0, 255).astype(np.int64)
        n = len(notes) - 3
        bits = code[:n]
        for j in range(3):
            bits = (bits << 16) + (gap[j : j + n] << 8) + code[j + 1 : j + 1 + n]
        variants.append(bits)
    return np.unique(np.minimum(*variants), return_counts=True)


def duplicates(ids, fps, packages):
    """Cosine screen on sqrt(count), verify >=80% multiset overlap vs larger."""
    sizes = np.array([c.sum() for k, c in fps])
    offsets = np.r_[0, np.cumsum([len(k) for k, c in fps])]
    keys = np.concatenate([k for k, c in fps])
    weights = np.concatenate([np.sqrt(c / c.sum()) for k, c in fps])
    _, col = np.unique(keys, return_inverse=True)
    mat = csr_matrix((weights, col, offsets))
    out = []
    for start in range(0, len(ids), 128):
        prod = (mat[start : start + 128] @ mat.T).tocoo()
        for i, j in zip(
            prod.row[prod.data >= 0.79999] + start, prod.col[prod.data >= 0.79999]
        ):
            if i >= j or packages[ids[i]] == packages[ids[j]]:
                continue
            larger = max(sizes[i], sizes[j])
            if min(sizes[i], sizes[j]) < 0.8 * larger:
                continue
            a, b = fps[i], fps[j]
            _, ia, ib = np.intersect1d(
                a[0], b[0], assume_unique=True, return_indices=True
            )
            share = float(np.minimum(a[1][ia], b[1][ib]).sum() / larger)
            if share >= 0.8:
                out.append((ids[i], ids[j], share))
    return out


def build(args):
    os.umask(0o077)
    maps = catalog(args.dump)
    packages = {b: h for h, group in maps.items() for b in group}
    out = CACHE / DECODER_HASH[:12]
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(encode, maps.items(), chunksize=6):
            rows.update(row)
    ids = sorted(b for b, r in rows.items() if "error" not in r)
    errors = Counter(r["error"] for r in rows.values() if "error" in r)
    print("Encoded", len(ids), "errors", errors.most_common(12), flush=True)
    (out / "coverage.json").write_text(json.dumps(rows, indent=2))
    if args.cache_only:
        return
    if not ids:
        raise RuntimeError("No charts available")
    if args.out.exists():
        raise FileExistsError(f"Refusing to change existing split: {args.out}")
    fps = []
    for b in ids:
        with np.load(out / f"{b}.npz") as z:
            fps.append(fingerprint(z["notes"]))
    dup = duplicates(ids, fps, packages)
    del fps
    representative = {h: h for h in maps}
    for a, b, _ in dup:
        u, v = sorted([representative[packages[a]], representative[packages[b]]])
        for h in representative:
            if representative[h] == v:
                representative[h] = u
    families = {b: representative[packages[b]] for b in ids}
    print("Cross-package copies", len(dup), flush=True)
    summary = prepare(args.dump, families, args.out)
    train, val = (load_pairs(args.out, k) for k in ("train", "val"))
    if set(train.families) & set(val.families):
        raise RuntimeError("overlapping families")
    assert not set(train.boards) & set(val.boards)
    # Remote sees just unlabelled charts and shuffled train pair outcomes.
    worker = args.out / "worker"
    worker.mkdir()
    rng = np.random.default_rng(args.seed)
    i, j, y = train.sample(rng, args.pairs)
    np.savez(
        worker / "draws.npz", i=i, j=j, y=y, seed=args.seed, n_train=len(train.boards)
    )
    all_ids = train.boards + val.boards
    columns = {k: [] for k in ("frame", "channel", "value", "events", "length")}
    density = []
    for b in all_ids:
        with np.load(out / f"{b}.npz") as z:
            for k in columns:
                columns[k].append(z[k])
            t = z["notes"][:, 0]
            density.append(len(t) / max(float(t[-1] - t[0]), 1.0))
    packed = {
        k: np.concatenate(v) if k != "length" else np.array(v)
        for k, v in columns.items()
    }
    for k in ("frame", "events"):
        packed[k + "_ptr"] = np.r_[0, np.cumsum(list(map(len, columns[k])))]
    np.savez_compressed(worker / "charts.npz", **packed)
    with zipfile.ZipFile(args.dump) as z, z.open(z.infolist()[0]) as stream:
        ext = {
            m["Id"]: -m["PredictedAcc"]
            for m in next(blocks(stream))
            if m["ModeName"] == "Standard"
        }
    refs = {
        "notes_per_second": np.asarray(density[-len(val.boards) :]),
        "negative_predicted_acc": np.array([ext[b] for b in val.boards]),
    }
    summary.update(
        decoder=DECODER_HASH,
        missing=dict(errors),
        duplicates=dup,
        represented_packages=len({packages[b] for b in ids}),
        verified_packages=sum(
            all(not rows[b].get("unverified") for b in targets)
            for targets in maps.values()
        ),
        val_sha256=hashlib.sha256((args.out / "val.npz").read_bytes()).hexdigest(),
        seed_model=args.seed,
        draws=len(i),
        collisions=sum(rows[b]["collisions"] for b in ids),
        cancellations=sum(rows[b]["cancellations"] for b in ids),
        length_seconds=np.quantile(packed["length"] / 100, [0, 0.5, 0.95, 1]).tolist(),
        worker_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in worker.glob("*.npz")
        },
        validation_references={
            name: val.evaluate(d, np.zeros_like(d)) for name, d in refs.items()
        },
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "families.json").write_text(json.dumps(families, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dump", type=Path)
    p.add_argument("--out", type=Path, default=CACHE / "pilot")
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pairs", type=int, default=30000)
    build(p.parse_args())
