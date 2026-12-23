"""Replay the regular Factor50 stream, check the 50 endpoint and advance 7042 steps."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_plan as gen, cnn_sv35_s24_train as s

STEPS = 7042
PLAN = s.ROOT / "to90/plans"


def build(seed, ctx):
    raw, selected, sizes, drop, lookup, table, policy, _ = ctx
    key = str(seed)
    head = gen.read(s.PLAN / "plans.json")["plans"][key]
    start = head["steps50"]
    with patch.object(gen.base, "batch", lambda groups, charts, loss: groups):
        groups, _, _ = gen.base.replay(raw, sizes, drop, seed, start + STEPS)
    anchors = [[lookup[r] for r in g] for g in groups["C"]]
    _, stream, _ = gen.paired(selected, anchors, seed, table, policy)
    end = head["prefix"]["steps"][-1]
    assert s.train.plan_digest(stream[:end]) == head["baseline"]
    assert s.train.plan_digest(stream[end:start]) == head["extension"]
    assert sum(len(x[3]) for x in stream[:start]) == head["total"]
    tail = stream[start:]
    entry = gen.base.save(PLAN / f"{seed}.npz", tail, [STEPS])
    parent = gen.read(s.ROOT / "D/bt" / key / "result.json")
    assert parent["config"]["total_views"] == head["total"]
    entry.update(
        offset=start,
        total=head["total"] + entry["views"][0],
        parent=parent["files"]["final.pt"],
        parent_state=parent["state"],
        prefix=head["through"],
    )
    print(seed, start, entry["views"], entry["total"], flush=True)
    return entry


def main():
    os.umask(0o077)
    PLAN.mkdir(parents=True, exist_ok=True)
    ctx = gen.inputs()
    meta = dict(
        source=s.train.digest(__file__),
        factor=s.train.digest(gen.__file__),
        train=gen.clean.manifest()["train"],
        oracle=s.train.digest(gen.ORACLE),
        bins=s.train.digest(gen.lam.POLICY),
        plans={str(i): build(i, ctx) for i in range(3)},
    )
    s.train.dump(PLAN / "plans.json", meta)


if __name__ == "__main__":
    main()
