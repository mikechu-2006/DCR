"""Build anonymous A995 plans. Match the frozen L/0 continuation, including draw order."""
from itertools import islice
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_nocap_budget_plan as bp  # noqa: E402
from dcr import cnn_p4 as p4  # noqa: E402

ROOT = p4.RUN_DIR / "old90"
PLAN = ROOT / "plans"
STEPS = 7042
train = bp.train


def prefix(seed):
    frozen = p4.manifest()["plans"][str(seed)]
    warm, joint = frozen["warm"][0], frozen["end"][0]
    steps = [warm, joint, 2*joint-warm]
    draws = p4.training_plan(seed, 600000)[:steps[-1]]
    if train.plan_digest(draws[:joint]) != frozen["sha256"]:
        raise ValueError("Invalid A995 prefix")
    labels = [np.zeros(len(item[1]), dtype=np.int8) for item in draws]
    with patch.object(bp, "PLAN", PLAN):
        ref = bp.export(str(seed), draws, labels, [g == 0 for g in labels])
    return dict(steps=steps, views=[sum(len(x[1]) for x in draws[:n]) for n in steps],
                prefix=frozen["sha256"], digest=ref["digest"], sha256=ref["sha256"])


def suffix(seed, rows, easy, ref):
    start = ref["steps"][-1]
    # replay only uses CAP to count endpoints with loss < CAP. Include exact passes.
    with patch.object(bp, "CAP", np.nextafter(bp.PASS, np.inf)):
        draws = list(islice(bp.replay(rows, easy, seed), start + STEPS))
    stream, counts, dropped = [list(v) for v in zip(*draws, strict=True)]
    if train.plan_digest(stream[:start]) != ref["digest"]:
        raise ValueError("Wrong 500k draw prefix")
    if train.plan_digest(stream) != train.plan_digest(p4.training_plan(seed, sum(len(i[1]) for i in stream))):
        raise ValueError("A995 sampler mismatch")
    stream, counts, dropped = stream[start:], counts[start:], dropped[start:]
    rng = np.random.default_rng(20261219 + seed)
    random = [bp.placebo(m, c, item[4], rng) for m, c, item in zip(dropped, counts, stream, strict=True)]
    for m, r, c, item in zip(dropped, random, counts, stream, strict=True):
        if sorted(zip(c[m], item[4][m])) != sorted(zip(c[r], item[4][r])):
            raise ValueError("Unmatched treatment")
    with patch.object(bp, "PLAN", PLAN):
        arms = {name: bp.export(f"{name}{seed}", stream, counts, mask) for name, mask in (
            ("Old90", [np.ones_like(m) for m in dropped]), ("F", [~m for m in dropped]),
            ("P", [~m for m in random]))}
    if any(a["zero_batches"] for a in arms.values()):
        raise ValueError("Empty step")
    if seed == 0:
        original = json.loads((bp.PLAN / "budget.json").read_text())
        if (arms["Old90"]["digest"] != original["plans"]["L"]["digest"]
                or ref["digest"] != original["old_digest"]):
            raise ValueError("Frozen L/0 differs")
    parent = json.loads((bp.base.ROOT / "V" / str(seed) / "result.json").read_text())
    return dict(arms=arms, overlap=int(sum((x & y).sum() for x, y in zip(dropped, random, strict=True))),
                v_parent=parent["files"]["final.pt"], v_schedule=parent["config"]["schedule"])


def main():
    os.umask(0o077)
    PLAN.mkdir(parents=True, exist_ok=True)
    rows = p4.load_records("train").sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    d, hashes = bp.reference()
    easy = bp.easy_flags(rows, d)
    meta = dict(protocol=p4.PROTOCOL, manifest=train.digest(p4.SPLIT_INFO),
                train=p4.manifest()["coverage"]["train"]["rows_sha256"],
                script=train.digest(__file__), reference=hashes, margin=bp.MARGIN,
                pass_acc=.965, n_witness=3, placebo_seed=20261219, plans={}, suffix={})
    for seed in range(3):
        ref = prefix(seed)
        meta["plans"][str(seed)] = ref
        meta["suffix"][str(seed)] = suffix(seed, rows, easy, ref)
    train.dump(PLAN / "plans.json", meta)


if __name__ == "__main__":
    main()
