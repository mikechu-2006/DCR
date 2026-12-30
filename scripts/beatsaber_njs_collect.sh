#!/usr/bin/env bash
# Pull one anonymous NJS run. Scores and the calibration labels stay local.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source_run=${1:?Supply the training directory as host:/data/...}
case "${2:-}" in
    "") target=runs/beatsaber/njs300k ;;
    --stem64) target=runs/beatsaber/njs64_300k ;;
    *) echo "Expected host:/run [--stem64]" >&2; exit 2 ;;
esac
mkdir -p "$target"
exec 9>"$target/.collect.lock"
flock -n 9
export RSYNC_RSH="${RSYNC_RSH:-ssh -J 10.123.4.84 -o BatchMode=yes -o ConnectTimeout=12}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - "${source_run%/}" "$target" "${2:-}" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.beatsaber_njs_validate import BASELINE, SEEDS, digest, evaluate

source, target = sys.argv[1], Path(sys.argv[2])
stem64 = sys.argv[3] == "--stem64"
data = Path("data/processed/beatsaber/njs300k")
pilot = Path("data/processed/beatsaber/pilot")
origin = target / ".collect.source"
if origin.exists() and origin.read_text().strip() != source:
    raise SystemExit("This directory already tracks a different run")

with TemporaryDirectory(dir=target) as tmp:
    stage = Path(tmp)
    run = stage / "run"
    # Use previously verified snapshots as rsync bases. No in-place transfers.
    for seed in SEEDS:
        dest = run / f"seed{seed}"
        dest.mkdir(parents=True)
        local = target / dest.name
        if local.is_symlink():
            raise SystemExit(f"Unexpected symlink: {local}")
        for path in local.glob("state_*.pt"):
            os.link(path, dest / path.name)
    subprocess.run([
        "rsync", "-rcs", "--timeout=120",
        "--include=/queue.log", "--include=/seed*.log",
        "--include=/run/", "--include=/run/seed[012]/",
        *(["--include=/queue.json", "--include=/replay.log",
           "--include=/run/replay/", "--include=/run/replay/seed[012]_[23]00000.npz"] if stem64 else []),
        *("--include=/run/seed[012]/" + name for name in
          ("config.json", "metrics.jsonl", "val_*.npz", "state_*.pt", "done.json")),
        "--exclude=*", "--", source + "/", str(stage) + "/",
    ], check=True)

    files = list(stage.glob("seed*.log")) + list(stage.glob("queue.log"))
    if stem64:
        files.extend(p for p in (stage/"queue.json", stage/"replay.log") if p.is_file())
        if (target / "replay").is_symlink():
            raise SystemExit("Unexpected replay symlink")
    configs = 0
    for seed in SEEDS:
        directory = run / f"seed{seed}"
        local = target / directory.name
        config = directory / "config.json"
        old = local / "config.json"
        if old.exists() and (not config.exists() or digest(old) != digest(config)):
            raise SystemExit(f"Refusing to replace a different run in {local}")
        if not config.exists():
            continue
        cfg = json.loads(config.read_text())
        configs += 1
        logged = {}
        metrics = directory / "metrics.jsonl"
        if metrics.is_file():
            with metrics.open() as f:
                for line in f:
                    if not line.endswith("\n"):
                        break
                    row = json.loads(line)
                    if row["event"] == "saved":
                        logged[row["seen"]] = row["sha256"]
        done = directory / "done.json"
        if done.is_file():
            final = json.loads(done.read_text())
            snapshot = directory / f"state_{cfg['draws']}.pt"
            if (final["seed"] != seed or final["seen"] != cfg["draws"]
                    or not snapshot.is_file() or digest(snapshot) != final["sha256"]):
                raise SystemExit(f"Invalid completed snapshot: {snapshot}")
            logged.setdefault(cfg["draws"], final["sha256"])
        for path in directory.glob("state_*.pt"):
            step = int(path.stem.split("_")[1])
            if step not in logged and not done.exists():
                # The worker atomically publishes a snapshot before appending its hash.
                continue
            if digest(path) != logged.get(step):
                raise SystemExit(f"Snapshot checksum mismatch: {path}")
            files.append(path)
        for path in directory.glob("val_*.npz"):
            if int(path.stem.split("_")[1]) in cfg["milestones"]:
                files.append(path)
        for path in (config, metrics, done):
            if path.is_file():
                files.append(path)
        for path in [*local.glob("val_*.npz"), *local.glob("done.json")]:
            if not (directory / path.name).is_file():
                raise SystemExit(f"Remote run is missing an existing artifact: {path}")

    if configs:
        # Validate staged runs first so a bad manifest or mixed seeds never replace a report.
        result = evaluate(run, data, pilot, baseline=BASELINE if stem64 else None)
        files.append(run / "validation.json")
        if stem64:
            for local in (target / "replay").glob("seed*.npz"):
                if local.name not in result["replay"] or digest(local) != result["replay"][local.name]:
                    raise SystemExit(f"Missing or changed training-chart replay: {local}")
            files.extend(run / "replay" / name for name in result["replay"])
    if not origin.exists() and files:
        origin.write_text(source + "\n")
    for path in files:
        dest = target / (path.relative_to(run) if path.is_relative_to(run) else path.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        path.replace(dest)
    if not configs or not any(result["seeds"].values()):
        print("尚未收到验证预测。训练可能还在排队，或尚未达到首个验证点。")
    else:
        for name, points in [*result["seeds"].items(), ("ensemble", result["ensemble"])]:
            if points:
                step = max(points, key=int)
                metrics = points[step]
                print(f"{name} @ {step}  acc={metrics['acc_record']:.3%}  NLL={metrics['nll']:.6f}")
        for step, row in result.get("stem64_minus_96", {}).items():
            print(f"64 - 96 @ {step}  ACC={row['acc_pp']['point']:+.3f} pp  NLL={row['nll']['point']:+.6f}")
        if stem64:
            print(f"512 张训练谱的冻结预测已回收 {len(result['replay'])}/6 份。")
        print(target / "validation.json")
PY
