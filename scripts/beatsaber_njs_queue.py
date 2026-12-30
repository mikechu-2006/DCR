"""Serial GPU queue for the three fixed NJS seeds. Run from the worker root."""

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.beatsaber_queue import RESERVED, available, report, status


def record(event, **fields):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    data = dict(time=stamp, pid=os.getpid(), event=event, **fields)
    tmp = Path("queue.json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace("queue.json")
    report(event, fields)


def complete(seed, total, *, stem64=False):
    directory = Path("run") / f"seed{seed}"
    done = directory / "done.json"
    if not done.exists():
        return False
    cfg = json.loads((directory / "config.json").read_text())
    expected = "H60-NJS-both-stem64" if stem64 else "H60-NJS-both"
    if cfg["model"] != expected or cfg["stem"] != (
        [64, 64, 96] if stem64 else [96] * 3
    ):
        raise RuntimeError(f"Unexpected architecture in {directory}")
    result = json.loads(done.read_text())
    final = directory / f"state_{total}.pt"
    if (
        result["seen"] != total
        or result["seed"] != seed
        or not (directory / f"val_{total}.npz").is_file()
        or hashlib.sha256(final.read_bytes()).hexdigest() != result["sha256"]
    ):
        raise RuntimeError(f"Invalid completed seed {seed}")
    return True


def try_seed(seed, devices, locks, *, stem64=False):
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
            except (ValueError, subprocess.CalledProcessError) as exc:
                report("unavailable", gpu, str(exc))
                continue
            record("running", seed=seed, gpu=gpu)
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
                (
                    "scripts/beatsaber_njs64_train.py"
                    if stem64
                    else "scripts/beatsaber_njs_train.py"
                ),
                "--seeds",
                str(seed),
                "--pause-file",
                "pause",
            ]
            with Path(f"seed{seed}.log").open("a") as log:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locks", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", required=True)
    parser.add_argument("--stem64", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    with Path("queue.lock").open("a") as queue:
        fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            subprocess.run(
                ["sha256sum", "--quiet", "--check", "worker.sha256"], check=True
            )
            meta = json.loads(Path("worker/manifest.json").read_text())
            if meta["seeds"] != [0, 1, 2] or meta["pairs"] != 300_000:
                raise ValueError("Expected three 300k plans")
            devices = [status(d, "gpu", "uuid") for d in args.devices]
            if not args.locks.is_dir() or not all(
                d.startswith("GPU-") and d != RESERVED for d in devices
            ):
                raise ValueError("Expected accessible GPU locks and eligible devices")
            record("ready", devices=devices, seeds=meta["seeds"], pairs=meta["pairs"])
            for seed in meta["seeds"]:
                if complete(seed, meta["pairs"], stem64=args.stem64):
                    continue
                while not Path("pause").exists():
                    if try_seed(seed, devices, args.locks, stem64=args.stem64):
                        break
                    record("waiting", seed=seed, pending=meta["seeds"][seed:])
                    time.sleep(30)
                if Path("pause").exists():
                    record("paused", seed=seed)
                    return
                if not complete(seed, meta["pairs"], stem64=args.stem64):
                    raise RuntimeError(f"Incomplete seed {seed}")
                record("finished_seed", seed=seed)
            record("complete", seeds=meta["seeds"])
        except Exception as exc:
            record("failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
