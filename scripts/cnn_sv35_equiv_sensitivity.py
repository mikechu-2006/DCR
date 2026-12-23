"""Label-free FP32 validation probe of reflection and 0..19 ms phase sensitivity.

Run python -B scripts/cnn_sv35_equiv_sensitivity.py to resume verified checkpoints.
Use --cached-only for a read-only summary. Each model's scale comes from its full
validation CSV, with one vote per chart. Seeds are averaged after normalization.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="3",
                      MKL_NUM_THREADS="3", NUMEXPR_NUM_THREADS="1")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4, cnn_sv35_raster as raster  # noqa: E402
from dcr.cnn_sv35_mirror import mirror_lanes  # noqa: E402
from scripts.cnn_sv35_train import NoSV  # noqa: E402

BASE = p4.RUN_DIR / "length"
ROOT = p4.RUN_DIR / "equiv"
OUT = ROOT / "sensitivity"
CODES = ("M", "H60", "MA", "HA")
LAYERS = ("short", "medium", "long")
SALT = "DCR-SV35-stability-v1/"
VIEWS = 21  # original, mirror at zero, then forward shifts 1..19 ms
BATCH = 3
TOL = 1e-4


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def publish(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def require(cfg, **values):
    for key, expected in values.items():
        if cfg.get(key) != expected:
            raise ValueError(f"Invalid {key}, expected {expected}")


def sample(stats):
    table = p4.chart_table().query("split == 'val'").copy()
    index = p4.history.CACHE_DIR / "index.json"
    if sha(index) != stats["cache_sha256"] or sha(p4.SPLIT_INFO) != stats["protocol_sha256"]:
        raise ValueError("Incorrect raster index or protocol")
    frames = {sid: n for sh in read(index)["shards"] for sid, n, *_ in sh["entries"]}
    table["frames"] = [frames[k] for k in table.index]
    layer = np.searchsorted([12000, 24000], table.frames.to_numpy())
    selected = []
    for i, group in enumerate(LAYERS):
        ids = sorted(table.index[layer == i],
                     key=lambda k: hashlib.sha256(f"{SALT}{k}".encode("ascii")).digest())
        if len(ids) < 8:
            raise ValueError("Not enough validation charts")
        for k in ids[:8]:
            row = table.loc[k]
            selected.append(dict(id=int(k), group=group, checksum=row.checksum,
                                 notes=int(row.notes), frames=int(row.frames), od=float(row.od)))
    return table, selected


def folder(code, seed):
    if code in ("M", "H60"):
        return BASE / str(seed) / code
    return ROOT / code / str(seed) / "joint"


def load(code, seed, table, selected, stats):
    src = folder(code, seed)
    row = read(src / "result.json")
    arm = "M" if code.startswith("M") else "H60"
    plan = p4.manifest()["plans"][str(seed)]
    ck_hash = sha(src / "final.pt")
    csv_hash = sha(src / "val_scores.csv")
    stats_hash = sha(BASE / "stats.json")
    if code in ("MA", "HA"):
        cfg = row["config"]
        require(cfg, code=code, c2=False, relative=False, jitter=True, random_mirror=True,
                mirror_prob=.5, views_per_chart=1, phase_ms=20, soft=False, soft_pool=False,
                schedule=plan["sha256"], stats=stats_hash, end_lr=.1, offset=plan["warm"][0],
                steps=plan["end"][0] - plan["warm"][0], views=plan["end"][1] - plan["warm"][1])
        require(row["files"], **{"final.pt": ck_hash, "val_scores.csv": csv_hash})
    else:
        cfg = row
        require(cfg, checkpoint_sha256=ck_hash, val_scores_sha256=csv_hash,
                schedule_sha256=plan["sha256"], stats_sha256=stats_hash,
                steps=plan["end"][0], views=plan["end"][1])
    require(cfg, protocol=p4.PROTOCOL, stage="joint", seed=seed, arm=arm, sv=False,
            od_input="head", power=2, scale=.4, objective="bt")
    ck = torch.load(src / "final.pt", map_location="cpu", weights_only=True)
    require(cfg, **ck["config"])
    model = NoSV(arm, seed, stats).eval()
    model.load_state_dict(ck["model"])
    if model.local.conv1.weight[:, 12:].count_nonzero():
        raise ValueError("Unexpected nonzero SV or OD inputs")
    raw = pd.read_csv(src / "val_scores.csv", float_precision="round_trip")
    values = raw.set_index("beatmap_id", verify_integrity=True)
    if set(values.index) != set(table.index):
        raise ValueError("Validation IDs differ")
    values = values.loc[table.index]
    np.testing.assert_array_equal(values.n_frames, table.frames)
    std = float(values.score.std(ddof=0))
    if not np.isfinite(values.score).all() or not std > 0:
        raise ValueError("Invalid validation score scale")
    identity = dict(protocol=p4.PROTOCOL, code=code, seed=seed, model=ck_hash,
                    validation=csv_hash, stats=stats_hash, scale=std,
                    sample=selected, salt=SALT, precision="cpu-fp32", version=1)
    return model, values.score, identity


@torch.inference_mode()
def probe(model, item, scaler):
    key = item["id"]
    ev = raster._events(p4.history.OSU_DIR / f"{key}.osu", item["checksum"], item["notes"])
    offsets = (0, 0, *range(1, 20))
    lengths = torch.tensor([raster._length(ev, d) for d in offsets])
    if lengths[0].item() != item["frames"]:
        raise ValueError("Reference length mismatch")
    # Give all views equal padded widths but preserve each exact effective length.
    width = ((int(lengths.max()) + 19) // 20 + 1) * 20
    x = np.zeros((VIEWS, 20, width), dtype=np.float32)
    p = np.zeros((VIEWS, width // 2), dtype=np.float32)
    for j, (offset, n) in enumerate(zip(offsets, lengths.tolist(), strict=True)):
        raster.rasterize(ev, x[j, :, :n], p[j, :(n+1)//2], offset=offset)
    np.testing.assert_array_equal(p.sum(1), np.full(VIEWS, len(ev)))
    x, p = torch.from_numpy(x), torch.from_numpy(p)
    x[1:2] = mirror_lanes(x[1:2])
    od = (item["od"] - scaler["mean"]) / scaler["std"]
    z = torch.full((VIEWS,), od, dtype=torch.float32)
    scores = []
    for start in range(0, VIEWS, BATCH):
        sl = slice(start, start+BATCH)
        scores.extend(model(x[sl], z[sl], p[sl], lengths[sl]).tolist())
    # Score the original once more alone with only the minimum even padding.
    # This also changes the query/key chunking in the CPU attention path.
    width0 = 2 * ((item["frames"] + 1) // 2)
    alone = model(x[:1, :, :width0].contiguous(), z[:1], p[:1, :width0//2], lengths[:1])
    return dict(id=key, phase=[scores[0], *scores[2:]], mirror=scores[1],
                batch_padding_abs=abs(alone.item() - scores[0]))


def validate(rows, sample):
    if len(rows) > len(sample):
        raise ValueError("Extra cached scores")
    for row, item in zip(rows, sample):
        if (row["id"] != item["id"] or len(row["phase"]) != 20
                or not np.isfinite([*row["phase"], row["mirror"], row["batch_padding_abs"]]).all()
                or not 0 <= row["batch_padding_abs"] <= TOL):
            raise ValueError(f"Invalid score or padding sensitivity for {item['id']}")


def run_one(code, seed, table, selected, stats, cached_only):
    model, reference, identity = load(code, seed, table, selected, stats)
    path = OUT / f"{code}_{seed}.json"
    old = read(path) if path.is_file() else {}
    rows = old["rows"] if old.get("identity") == identity else []
    validate(rows, selected)
    start = time.monotonic()
    if not cached_only:
        for item in selected[len(rows):]:
            rows.append(probe(model, item, stats["scaler"]))
            validate(rows, selected)
            publish(path, dict(identity=identity, rows=rows))
            print(code, seed, len(rows), "/", len(selected), f"{time.monotonic()-start:.1f}s", flush=True)
    if len(rows) != len(selected):
        return None
    phase = np.array([r["phase"] for r in rows])
    mirror = np.array([r["mirror"] for r in rows])
    metrics = np.column_stack([abs(mirror-phase[:, 0]), phase.std(axis=1), np.ptp(phase, axis=1)])
    measures = metrics / identity["scale"]
    offset = phase[:, 0] - reference.loc[[r["id"] for r in rows]].to_numpy()
    return dict(scale=identity["scale"], batch_padding_max=max(r["batch_padding_abs"] for r in rows),
                archived_bf16_mae=float(abs(offset).mean()), raw=metrics.mean(0).tolist(),
                normalized=measures.mean(0).tolist(),
                layers={k: part.mean(0).tolist() for k, part in zip(LAYERS, np.split(measures, 3))})


def aggregate(results, selected):
    report = dict(protocol=p4.PROTOCOL, charts=selected, labels=["mirror_mae", "phase_std", "phase_range"],
                  by_seed=results, mean={}, paired={})
    for name, values in results.items():
        if values:
            report["mean"][name] = np.mean([v["normalized"] for v in values.values()], axis=0).tolist()
    for aug, baseline in (("MA", "M"), ("HA", "H60")):
        common = sorted(results[aug].keys() & results[baseline].keys())
        if common:
            delta = [np.subtract(results[aug][s]["normalized"], results[baseline][s]["normalized"])
                     for s in common]
            report["paired"][f"{aug}-{baseline}"] = dict(seeds=common, delta=np.mean(delta, axis=0).tolist())
    return report


def main(cached_only):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    stats = read(BASE / "stats.json")
    table, selected = sample(stats)
    runs = {code: {} for code in CODES}
    ready = [(c, s) for s in range(3) for c in CODES if (folder(c, s)/"result.json").is_file()]
    for code, seed in ready:
        row = run_one(code, seed, table, selected, stats, cached_only)
        if row:
            runs[code][seed] = row
            print(code, seed, row["normalized"], "padding", row["batch_padding_max"], flush=True)
    report = aggregate(runs, selected)
    if not cached_only:
        publish(OUT / "summary.json", report)
    print(json.dumps({k: report[k] for k in ("labels", "mean", "paired")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-only", action="store_true")
    args = parser.parse_args()
    if args.cached_only:
        main(True)
    else:
        os.umask(0o077)
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "probe.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            main(False)
