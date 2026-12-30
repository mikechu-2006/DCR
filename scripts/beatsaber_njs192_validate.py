"""Verify and score the 900k phase-augmented Beat Saber run against 96-wide seed 0."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, NamedTemporaryFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.beatsaber_njs_pairwise import compare
from scripts.beatsaber_njs_validate import BASELINE, ROOT, digest, score, validate_data

TARGET = ROOT / "runs/beatsaber/njs192_900k"
DATA = ROOT / "data/processed/beatsaber/njs192_900k"
BASE_DATA = DATA.parent / "njs300k"
PILOT = DATA.parent / "pilot"
BASE_STEP = 300000
TOTAL = 900000
STEPS = [
    2000,
    10000,
    30000,
    60000,
    100000,
    150000,
    200000,
    250000,
    300000,
    400000,
    500000,
    600000,
    700000,
    800000,
    900000,
]
REPLAY = [200000, 300000, 600000, 900000]
LOGS = ("queue.json", "queue.log", "session.log", "seed0.log", "replay.log")
MODEL = "H60-NJS-both-stem192-phase"
SOURCES = {
    "dcr/beatsaber_charts.py",
    "dcr/beatsaber_njs192.py",
    "dcr/beatsaber_phase.py",
    "scripts/beatsaber_njs192_train.py",
}


def read(path):
    return json.loads(path.read_text())


def inputs(data, pilot, base_data):
    """Check identical chart order, NJS and all 300k sampled prefix pairs."""
    parent, summary, val = validate_data(base_data, pilot)
    manifest = read(data / "manifest.json")
    if (
        manifest["seeds"] != [0]
        or manifest["pairs"] != TOTAL
        or parent["pairs"] != BASE_STEP
        or manifest["prefix_pairs"] != BASE_STEP
        or manifest["phase_ms"] != 20
        or manifest["baseline_manifest_sha256"] != digest(base_data / "manifest.json")
        or any(
            manifest[k] != parent[k]
            for k in (
                "n_train",
                "n_val",
                "njs_mean",
                "njs_std",
                "train_sha256",
                "val_sha256",
                "snapshot_sha256",
            )
        )
        or any(
            manifest["files"][k] != parent["files"][k]
            for k in ("njs.npy", "charts.npz")
        )
    ):
        raise ValueError("Training or validation data differ from the 300k reference")
    for name in ("charts.npz", "njs.npy", "draws_0.npz", "phase_events.npz"):
        path = data / name
        if digest(path) != manifest["files"][name]:
            raise ValueError(f"Different worker data: {path}")
    n = manifest["n_train"]
    with np.load(data / "draws_0.npz") as z, np.load(base_data / "draws_0.npz") as old:
        i, j, y = z["i"], z["j"], z["y"]
        if (
            int(z["seed"]) != 0
            or int(z["n_train"]) != n
            or not i.shape == j.shape == y.shape == (TOTAL,)
            or i.dtype.kind not in "iu"
            or j.dtype.kind not in "iu"
            or (i == j).any()
            or min(i.min(), j.min()) < 0
            or max(i.max(), j.max()) >= n
            or not np.isin(y, [0, 0.5, 1]).all()
            or any(
                not np.array_equal(arr[:BASE_STEP], old[k])
                for arr, k in zip((i, j, y), "ijy")
            )
        ):
            raise ValueError("Invalid 900k draws or different 300k prefix")
    return manifest, summary, val


def check_config(config, manifest, sha, base):
    expected = dict(
        seed=0,
        model=MODEL,
        draws=TOTAL,
        stem=[192, 192, 96],
        model_parameters=922947,
        manifest_sha256=sha,
        milestones=STEPS,
        threshold=0.4,
        lr=0.0005,
        batch=16,
        frames=128000,
        add_scale_after=100000,
        lr_warmup=9000,
        phase_ms=20,
        njs_mean=manifest["njs_mean"],
        njs_std=manifest["njs_std"],
    )
    diff = [k for k, v in expected.items() if config.get(k) != v]
    if diff:
        raise ValueError(f"Unexpected training configuration: {diff}")
    if (
        base["seed"] != 0
        or base["model"] != "H60-NJS-both"
        or base["draws"] != BASE_STEP
        or base["stem"] != [96] * 3
        or set(config["sources"]) != set(base["sources"]) | SOURCES
        or any(config["sources"][k] != v for k, v in base["sources"].items())
    ):
        raise ValueError("Unmatched 96-wide seed 0 training protocol")
    return [
        k
        for k, v in config["sources"].items()
        if not (ROOT / k).resolve().is_relative_to(ROOT)
        or not (ROOT / k).is_file()
        or digest(ROOT / k) != v
    ]


def verified_points(seed):
    """Publish only matched predictions and states with logged checksums."""
    hashes = {"saved": {}, "validation": {}}
    log = seed / "metrics.jsonl"
    if log.is_file():
        with log.open() as f:
            for line in f:
                if not line.endswith("\n"):
                    break
                event = json.loads(line)
                if event["seed"] != 0:
                    raise ValueError("Different seed in training log")
                kind = event["event"]
                if kind in hashes:
                    hashes[kind][event["seen"]] = event["sha256"]
    points = {}
    for step in STEPS:
        state = seed / f"state_{step}.pt"
        pred = seed / f"val_{step}.npz"
        # A collection can run between a file rename and the corresponding log line.
        if (
            not state.is_file()
            or not pred.is_file()
            or not all(step in h for h in hashes.values())
        ):
            continue
        if (
            digest(state) != hashes["saved"][step]
            or digest(pred) != hashes["validation"][step]
        ):
            raise ValueError(f"Checkpoint or prediction checksum mismatch at {step}")
        points[step] = (hashes["saved"][step], hashes["validation"][step])
    done = seed / "done.json"
    if done.exists():
        row = read(done)
        if (
            row["seed"] != 0
            or row["seen"] != TOTAL
            or set(points) != set(STEPS)
            or points[TOTAL][0] != row["sha256"]
        ):
            raise ValueError("Incomplete or corrupt completed run")
    return points, done.exists()


def replay_checks(folder, n_train, points):
    """The optional FP32 training-chart replays can arrive after training."""
    checked = {}
    for step in REPLAY:
        path = folder / f"replay/seed0_{step}.npz"
        if not path.is_file():
            continue
        expected = np.sort(
            np.random.default_rng(20261228).choice(n_train, 512, replace=False)
        )
        with np.load(path) as z:
            ids, d, u, beta = z["ids"], z["d"], z["u"], z["beta"]
            if (
                step not in points
                or str(z["sha"]) != points[step][0]
                or ids.dtype.kind not in "iu"
                or not np.array_equal(np.sort(ids), expected)
                or d.shape != ids.shape
                or u.shape != ids.shape
                or not np.isfinite(d).all()
                or not np.isfinite(u).all()
                or (np.abs(u) > 0.70001).any()
                or beta.ndim != 0
                or not np.isfinite(beta)
                or beta <= 0
            ):
                raise ValueError(f"Unmatched training-chart replay: {path}")
        checked[path.name] = digest(path)
    return checked


def vectors(path):
    with np.load(path) as z:
        return z["d"].astype(float), z["u"].astype(float)


def evaluate(folder, data=DATA, pilot=PILOT, base_data=BASE_DATA, baseline=BASELINE):
    if folder.resolve() == baseline.resolve():
        raise ValueError("Use a separate directory for the 900k run")
    seed = folder / "seed0"
    manifest, summary, val = inputs(data, pilot, base_data)
    sha = digest(data / "manifest.json")
    cfg = read(seed / "config.json")
    base = read(baseline / "seed0/config.json")
    mismatches = check_config(cfg, manifest, sha, base)
    source = read(baseline / "validation.json")
    if (
        source["validation"] != summary
        or source["manifest_sha256"] != digest(base_data / "manifest.json")
        or base["manifest_sha256"] != source["manifest_sha256"]
    ):
        raise ValueError("Unmatched reference validation")
    base_metrics = source["seeds"]["0"][str(BASE_STEP)]
    base_path = baseline / f"seed0/val_{BASE_STEP}.npz"
    if digest(base_path) != base_metrics["prediction_sha256"]:
        raise ValueError("Seed 0 reference prediction checksum mismatch")
    ref = vectors(base_path)
    points, complete = verified_points(seed)
    results, deltas = {}, {}
    for step, (state_sha, pred_sha) in points.items():
        d, u = vectors(seed / f"val_{step}.npz")
        if (np.abs(u) > 0.70001).any() or (step <= cfg["add_scale_after"] and u.any()):
            raise ValueError(f"Unexpected scale at {step}")
        stats = score(val, d, u, summary["pairs"])
        stats.update(prediction_sha256=pred_sha, state_sha256=state_sha)
        results[str(step)] = stats
        if step in (BASE_STEP, TOTAL):
            diff = compare(val, (d, u), ref, stats, base_metrics)
            diff["spearman_lw"] = stats["spearman_lw"] - base_metrics["spearman_lw"]
            deltas[str(step)] = diff
    report = dict(
        manifest_sha256=sha,
        draws=TOTAL,
        validation=summary,
        seeds={"0": results},
        protocol=cfg,
        local_source_mismatches=mismatches,
        complete=complete,
        reference=dict(
            seed=0, draws=BASE_STEP, stem=base["stem"], metrics=base_metrics
        ),
        stem192_minus_96_seed0=deltas,
        replay=replay_checks(folder, manifest["n_train"], points),
    )
    with NamedTemporaryFile(mode="w", dir=folder, delete=False) as tmp:
        tmp.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    Path(tmp.name).replace(folder / "validation.json")
    return report


def collect(source, target=TARGET, **options):
    """Stage all downloads. Keep the previous report untouched on verification failure."""
    target.mkdir(parents=True, exist_ok=True)
    with (target / ".collect.lock").open("a") as lock, TemporaryDirectory(
        dir=target
    ) as temp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        origin = target / ".collect.source"
        if origin.exists() and origin.read_text().strip() != source:
            raise ValueError("This directory already tracks a different run")
        stage = Path(temp)
        run = stage / "run"
        for name in ("seed0", "replay"):
            if (target / name).is_symlink():
                raise ValueError(f"Unexpected symlink: {target/name}")
        # rsync's destination root mirrors the remote run/ prefix.
        (run / "seed0").mkdir(parents=True)
        include = [
            *("/" + log for log in LOGS),
            "/run/",
            "/run/seed0/",
            "/run/replay/",
            *(
                "/run/seed0/" + key
                for key in (
                    "config.json",
                    "metrics.jsonl",
                    "done.json",
                    "state_*.pt",
                    "val_*.npz",
                )
            ),
            *(f"/run/replay/seed0_{t}.npz" for t in REPLAY),
        ]
        # Use independent files here to keep the previous run immutable on failure.
        for state in (target / "seed0").glob("state_*.pt"):
            shutil.copyfile(state, run / "seed0" / state.name)
        subprocess.run(
            [
                "rsync",
                "-rcs",
                "--timeout=120",
                *("--include=" + p for p in include),
                "--exclude=*",
                "--",
                source + "/",
                str(stage) + "/",
            ],
            check=True,
        )
        files = [stage / name for name in LOGS if (stage / name).is_file()]
        seed = run / "seed0"
        cfg = seed / "config.json"
        old = target / "seed0/config.json"
        if old.is_file() and (not cfg.is_file() or digest(cfg) != digest(old)):
            raise ValueError("Refusing to replace a different seed 0")
        report = None
        if cfg.is_file():
            report = evaluate(run, **options)
            files.extend(
                seed / name
                for name in ("config.json", "metrics.jsonl", "done.json")
                if (seed / name).is_file()
            )
            for key in report["seeds"]["0"]:
                files.extend([seed / f"state_{key}.pt", seed / f"val_{key}.npz"])
            files.extend(run / "replay" / name for name in report["replay"])
            prior = target / "validation.json"
            if prior.exists():
                previous = read(prior)
                if previous["complete"] and not report["complete"]:
                    raise ValueError("Missing prior completion marker")
                for key, item in previous["seeds"]["0"].items():
                    current = report["seeds"]["0"].get(key, {})
                    if any(
                        current.get(k) != item[k]
                        for k in ("state_sha256", "prediction_sha256")
                    ):
                        raise ValueError(f"Prior validation point changed: {key}")
                if not previous["replay"].items() <= report["replay"].items():
                    raise ValueError("Prior training-chart replay changed")
            files.append(run / "validation.json")
        if not origin.exists() and files:
            origin.write_text(source + "\n")
        for f in files:
            dest = target / (f.relative_to(run) if f.is_relative_to(run) else f.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            f.replace(dest)
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", metavar="HOST:PATH")
    p.add_argument("--folder", type=Path, default=TARGET)
    args = p.parse_args()
    result = (
        collect(args.collect, args.folder) if args.collect else evaluate(args.folder)
    )
    if not result or not result["seeds"]["0"]:
        print("尚未收到通过校验的验证快照。")
        return
    last = max(result["seeds"]["0"], key=int)
    stats = result["seeds"]["0"][last]
    print(
        f"seed 0 @ {last}  ACC={stats['acc_record']:.3%}  ρ={stats['spearman_lw']:.5f}  NLL={stats['nll']:.6f}"
    )
    for key, row in result["stem192_minus_96_seed0"].items():
        print(
            f"192 @ {key} − 96 @ 300000（同一 seed 0）  ACC={row['acc_pp']['point']:+.3f} pp  NLL={row['nll']['point']:+.6f}"
        )
    print(f"512 张训练谱的冻结预测已回收 {len(result['replay'])}/4 份。")
    print(args.folder / "validation.json")


if __name__ == "__main__":
    main()
