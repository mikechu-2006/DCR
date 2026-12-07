#!/usr/bin/env python3
"""Pick the shared comparison epoch for the paired radius experiment.

Both arms train until the later of the two pace-synced early stops.  This
script waits for both summary.json files, then writes

  E = min(max_epochs, max(stop_epoch_count), min(last_epoch_count))

so both arms have a checkpoint after exactly E epochs.  Epoch count is
1-based (ep01 = after the first epoch = checkpoints/epoch00.pt).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--wait-minutes", type=float, default=45.0)
    ap.add_argument("--max-epochs", type=int, default=10)
    args = ap.parse_args()
    root = args.root
    plan_path = root / "epoch_plan.json"
    # The two GPUs can be scheduled far apart (queue).  The arm that finishes
    # pretraining first must not guess: wait long enough for the peer summary
    # so the shared comparison epoch is defined from both curves.  All callers
    # return immediately once both summaries exist, so this only lengthens the
    # fallback timeout.
    wait_minutes = max(float(args.wait_minutes), 150.0)
    t0 = time.time()
    while True:
        summ = {}
        for r in ("l128", "l512"):
            p = root / "pretrain" / r / "s0" / "summary.json"
            summ[r] = json.loads(p.read_text()) if p.exists() else None
        if all(v is not None for v in summ.values()):
            break
        if time.time() - t0 > wait_minutes * 60:
            print(f"[epoch-plan] peer summary missing after {wait_minutes} min; "
                  f"available={ {r: v is not None for r, v in summ.items()} }")
            have = [r for r, v in summ.items() if v is not None]
            if not have:
                raise SystemExit("no summaries available")
            for r, v in summ.items():
                if v is None:
                    print(f"[epoch-plan] WARN using {have[0]} to fill {r}")
            ref = summ[have[0]]
            for r, v in summ.items():
                if v is None:
                    summ[r] = dict(ref)
            break
        time.sleep(20)

    def stop_count(s):
        last = int(s["last_epoch"]) + 1
        st = s.get("stop_epoch")
        return last if st is None else int(st) + 1

    last_n = {r: int(s["last_epoch"]) + 1 for r, s in summ.items()}
    stop_n = {r: stop_count(s) for r, s in summ.items()}
    E = min(int(args.max_epochs), max(stop_n.values()), min(last_n.values()))
    plan = {
        "E": int(E),
        "stop_epoch_count": stop_n,
        "last_epoch_count": last_n,
        "best_epoch_count": {r: int(s["best_epoch"]) + 1 for r, s in summ.items()},
        "best_val": {r: float(s["best_val"]) for r, s in summ.items()},
        "upper_window": {r: int(s["upper_window"]) for r, s in summ.items()},
        "elapsed_s": {r: s.get("elapsed_s") for r, s in summ.items()},
        "generated_at": time.strftime("%F %T"),
    }
    tmp = plan_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, indent=2) + "\n")
    tmp.replace(plan_path)
    print("[epoch-plan]", json.dumps(plan, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
