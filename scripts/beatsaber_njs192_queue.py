"""Run a single phase-augmented seed on one idle project GPU."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.beatsaber_queue import RESERVED, available, status, report
from scripts.beatsaber_njs_queue import record


def complete():
    parent = Path("run/seed0")
    if not (parent / "done.json").exists():
        return False
    desc = json.loads((parent / "config.json").read_text())
    done = json.loads((parent / "done.json").read_text())
    if (
        desc["model"] != "H60-NJS-both-stem192-phase"
        or desc["stem"] != [192, 192, 96]
        or done["seed"] != 0
        or done["seen"] != 900000
        or not (parent / "val_900000.npz").is_file()
        or hashlib.sha256((parent / "state_900000.pt").read_bytes()).hexdigest()
        != done["sha256"]
    ):
        raise RuntimeError("Invalid completed run")
    return True


def try_run(devices, locks):
    for gpu in devices:
        with (locks / f"{gpu}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            try:
                if not available(gpu):
                    continue
                time.sleep(10)
                if Path("pause").exists() or not available(gpu):
                    continue
            except (ValueError, subprocess.CalledProcessError) as err:
                report("unavailable", gpu, str(err))
                continue
            record("running", gpu=gpu, seed=0)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpu,
                OMP_NUM_THREADS="2",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                PYTHONNOUSERSITE="1",
            )
            cmd = [
                "nice",
                "-n",
                "10",
                sys.executable,
                "-Bu",
                "scripts/beatsaber_njs192_train.py",
                "--seeds",
                "0",
                "--pause-file",
                "pause",
            ]
            with Path("seed0.log").open("a") as log:
                subprocess.run(
                    cmd,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),),
                    check=True,
                )
            return True
    return False


def queue(args):
    subprocess.run(["sha256sum", "--quiet", "-c", "worker.sha256"], check=True)
    meta = json.loads(Path("worker/manifest.json").read_text())
    if meta["seeds"] != [0] or meta["pairs"] != 900000 or meta["phase_ms"] != 20:
        raise ValueError("Unexpected training schedule")
    devices = [status(d, "gpu", "uuid") for d in args.devices]
    if not args.locks.is_dir() or any(
        d == RESERVED or not d.startswith("GPU-") for d in devices
    ):
        raise ValueError("Expected available locks and eligible devices")
    record("ready", devices=devices, seeds=[0], pairs=900000)
    while not complete():
        if Path("pause").exists():
            record("paused", seed=0)
            return
        if try_run(devices, args.locks):
            if not complete() and not Path("pause").exists():
                raise RuntimeError("Missing final checkpoint")
        else:
            record("waiting", seed=0, pending=[0])
            time.sleep(30)
    record("complete", seeds=[0], pairs=900000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locks", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with Path("queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            queue(args)
        except Exception as exc:
            record("failed", error=str(exc))
            raise
