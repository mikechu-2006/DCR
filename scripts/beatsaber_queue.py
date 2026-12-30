"""Wait on one project GPU lock and run the single Beat Saber pilot."""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

RESERVED = "GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5"


def status(gpu, kind, fields):
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu,
            f"--query-{kind}={fields}",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()


def available(gpu):
    free, load = map(int, status(gpu, "gpu", "memory.free,utilization.gpu").split(","))
    if free < 16000 or load > 15:
        return False
    for line in status(
        gpu, "compute-apps", "process_name,used_gpu_memory"
    ).splitlines():
        name, mem = line.split(", ")
        if name != "/usr/bin/sunshine" or int(mem) >= 300:
            return False
    return True


def report(*args):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), *args, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locks", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", required=True)
    parser.add_argument("--cpu-start", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    devices = [status(d, "gpu", "uuid") for d in args.devices]
    if not all(d.startswith("GPU-") and d != RESERVED for d in devices):
        raise ValueError("Invalid device selection")
    if not args.locks.is_dir():
        raise FileNotFoundError(args.locks)
    subprocess.run(["sha256sum", "--check", "worker.sha256"], check=True)
    with Path("queue.lock").open("a") as queue:
        fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = Path("gpu-ready")
        config = Path("run/config.json")
        cpu = None
        command = [
            "nice",
            "-n",
            "10",
            sys.executable,
            "-Bu",
            "scripts/beatsaber_pilot.py",
        ]
        while True:
            if cpu is not None and cpu.poll() is not None:
                if cpu.returncode != 0:
                    raise RuntimeError(f"CPU training exited with {cpu.returncode}")
                report("completed on CPU")
                return
            for gpu in devices:
                with (args.locks / (gpu + ".lock")).open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if not available(gpu):
                        continue
                    time.sleep(10)
                    if not available(gpu):
                        continue
                    if cpu is not None:
                        marker.touch()
                        if cpu.wait() != 0:
                            raise RuntimeError("Cannot transfer CPU run")
                        cpu = None
                        if not available(gpu):
                            continue
                    env = dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=gpu,
                        OMP_NUM_THREADS="2",
                        MKL_NUM_THREADS="1",
                        OPENBLAS_NUM_THREADS="1",
                        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                        PYTHONNOUSERSITE="1",
                    )
                    report("starting", gpu)
                    subprocess.run(
                        command + ["--memory-gib", "14"],
                        env=env,
                        pass_fds=(lock.fileno(),),
                        check=True,
                    )
                    report("completed", gpu)
                    return
            if (
                args.cpu_start
                and cpu is None
                and (
                    not config.exists()
                    or json.loads(config.read_text())["device"] == "cpu"
                )
            ):
                marker.unlink(missing_ok=True)
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    OMP_NUM_THREADS="8",
                    MKL_NUM_THREADS="8",
                    OPENBLAS_NUM_THREADS="1",
                    PYTHONNOUSERSITE="1",
                )
                report("starting on CPU")
                cpu = subprocess.Popen(
                    command + ["--device", "cpu", "--yield-file", str(marker)],
                    env=env,
                    pass_fds=(queue.fileno(),),
                )
            report("waiting for an idle GPU", args.devices)
            time.sleep(30)


if __name__ == "__main__":
    main()
