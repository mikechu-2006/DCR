"""Pull the unfinished hybrid array's outputs and summarize complete matched groups."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cnn_rf_resume import OUTPUT, task  # noqa: E402

LOGS = OUTPUT / "resume_logs"
TASKS = tuple(range(13, 24))
FILES = ("config.json", "events.jsonl", "result.json", "val_scores.csv", "final.pt", "diagnostics.json")


def pull(source):
    # No input data, in-progress model checkpoints, or original A800 endpoints.
    include = ["resume_logs/", "resume_logs/preflight_?.json", "resume_logs/*.done", "resume_logs/*.log"]
    include.extend(f"{seed}/" for seed in range(3))
    for index in TASKS:
        arm, seed = task(index)
        folder = f"{seed}/{arm}/"
        include.append(folder)
        include.extend(folder + name for name in FILES)
    subprocess.run(["rsync", "-rt", "--chmod=D700,F600", "--timeout=90",
                    "-e", "ssh -o BatchMode=yes -o ConnectTimeout=12",
                    *("--include=/" + name for name in include), "--exclude=*", "--",
                    source.rstrip("/") + "/runs/cnn_p4/rf15/", str(OUTPUT) + "/"],
                   cwd=ROOT, check=True, timeout=180)


def completed(index):
    arm, seed = task(index)
    folder = OUTPUT / str(seed) / arm
    if not (LOGS / f"{index}.done").is_file() or not all((folder / f).is_file() for f in FILES):
        return False
    row, diag = (json.loads((folder / f).read_text()) for f in ("result.json", "diagnostics.json"))
    if ((row["arm"], row["seed"], row["stage"]) != (arm, seed, "joint")
            or diag["checkpoint_sha256"] != row["checkpoint_sha256"]
            or (arm.startswith("R") and "raw_validation" not in diag)):
        raise ValueError(f"Unexpected endpoint for {index}")
    return True


def report(name, *options):
    path = OUTPUT / f"{name}.json"
    if path.with_name(name + "_positions.json").exists():
        return
    for script, args in (("summary", [*options, "--output", str(path)]), ("review", [str(path)])):
        subprocess.run([sys.executable, "-B", f"scripts/cnn_rf_{script}.py", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="SSH login and remote working directory in host:path format")
    parser.add_argument("--wait-hours", type=float, default=0., help="Keep collecting for up to this long")
    args = parser.parse_args()
    if ":" not in args.source or args.source.startswith("-"):
        parser.error("Expected an SSH source")
    os.umask(0o077)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    LOGS.mkdir(exist_ok=True, parents=True)
    deadline = time.monotonic() + args.wait_hours*3600
    with (LOGS / "collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                pull(args.source)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                if time.monotonic() >= deadline:
                    raise
                print(datetime.now().isoformat(), "transfer will retry", exc, flush=True)
            else:
                done = {i for i in TASKS if completed(i)}
                print(datetime.now().isoformat(), "completed", sorted(done), flush=True)
                if set(range(18, 24)) <= done:
                    report("summary_60s", "--hybrids", "H60", "R60")
                if len(done) == len(TASKS):
                    report("summary")
                    report("summary_same_device", "--seeds", "1", "2")
                    return
            if time.monotonic() >= deadline:
                if args.wait_hours > 0:
                    raise TimeoutError("Some tasks are still missing. Remote workers have not been interrupted.")
                return
            time.sleep(min(240., max(0., deadline-time.monotonic())))


if __name__ == "__main__":
    main()
