#!/usr/bin/env python3
"""Read the latest logged CNN experiment state without importing torch."""
import argparse
import json
from collections import Counter
from pathlib import Path


def stages():
    for seed in range(3):
        yield f"{seed}/warm/A"
        if seed == 0:
            for arm in "BCDE":
                yield f"{seed}/frozen/{arm}"
        for arm in "ABCDE":
            yield f"{seed}/joint/{arm}"


def inspect_stage(directory):
    checkpoint = (directory / "final.pt").is_file()
    log = directory / "events.jsonl"
    data, warnings = {}, []
    if log.is_file():
        with log.open(encoding="utf-8", errors="replace") as stream:
            for n, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    if not isinstance(entry, dict) or "event" not in entry:
                        raise ValueError("missing event")
                except ValueError:
                    warnings.append(f"skipped malformed or incomplete line {n}")
                    continue
                if entry["event"] == "start":
                    data.clear()
                data.update(entry)
    event = data.get("event")
    if event == "error":
        warnings.append(str(data.get("message", "no error message")))
    elif event == "done" and not checkpoint:
        warnings.append("done logged but final.pt missing")
        event = "incomplete"
    elif checkpoint and event != "done":
        warnings.append("final.pt present without a final done event")
        event = "incomplete"
    return event or "pending", data, warnings


def number(data, key, digits):
    x = data.get(key)
    return f"{x:.{digits}f}" if isinstance(x, (int, float)) else "-"


def show_benchmark(path):
    if not path.is_file():
        return
    bench = json.loads(path.read_text())
    print("Benchmark", bench.get("gpu") or "CPU", bench.get("autocast") or "fp32")
    print("arm   steps     s/step    p50 s    p95 s    views/s   peak GiB   longest s   longest GiB")
    for arm, result in bench["arms"].items():
        m, long = result["measured"], result["longest"]
        print(f"{arm:<3} {m['steps']:>7} {number(m, 'seconds_per_step', 4):>10} "
              f"{number(m, 'p50_seconds', 3):>8} {number(m, 'p95_seconds', 3):>8} "
              f"{number(m, 'views_per_second', 1):>10} {number(m, 'peak_gib', 2):>10} "
              f"{number(long, 'seconds', 3):>11} {number(long, 'peak_gib', 2):>13}")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/cnn_p4"))
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error(f"run directory missing: {args.run_dir}")
    show_benchmark(args.run_dir / "benchmark.json")
    counts, messages = Counter(), []
    print("stage       last event          step          pair views     loss   s/step"
          "   val NLL     beta  last logged time")
    for stage in stages():
        event, data, warnings = inspect_stage(args.run_dir / stage)
        counts[event] += 1
        step = f"{data.get('step', '-')}/{data.get('total_steps', '-')}"
        views = f"{data.get('views', '-')}/{data.get('total_views', '-')}"
        print(f"{stage:<11} {event:<11} {step:>12} {views:>19} "
              f"{number(data, 'loss', 5):>8} {number(data, 'seconds_per_step', 3):>8} "
              f"{number(data, 'nll', 6):>9} {number(data, 'beta', 4):>8}  {data.get('time', '-')}")
        messages.extend(f"{stage}: {msg}" for msg in warnings)
    total = sum(counts.values())
    print(f"Completed {counts['done']}/{total} stages, pending {counts['pending']}, "
          f"errors {counts['error']}, incomplete {counts['incomplete']}")
    for line in messages:
        print(line)


if __name__ == "__main__":
    main()
