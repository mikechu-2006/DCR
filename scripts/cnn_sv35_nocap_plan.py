"""Export the paired 500k draws without player IDs, timestamps or absolute outcomes."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_train as train  # noqa: E402

PROTOCOL = "cnn_p4_fixed180_nocap_s1_sv35"
ROOT = Path(__file__).resolve().parents[1] / "runs/cnn_p4_sv35_nocap"
PLAN = ROOT / "plans"


def unpack(path):
    with np.load(path, allow_pickle=False) as z:
        ci, pi = z["ci"], z["pi"]
        keys, a, b, y, w = [z[k] for k in ("ids", "a", "b", "y", "w")]
    return [(keys[j:k].tolist(), a[lo:r].astype(np.int64), b[lo:r].astype(np.int64), y[lo:r], w[lo:r])
            for j, k, lo, r in zip(ci[:-1], ci[1:], pi[:-1], pi[1:], strict=True)]


def export(seed):
    from dcr import cnn_p4_nocap as data
    if data.PROTOCOL != PROTOCOL or data.RUN_DIR != ROOT:
        raise ValueError("Protocol mismatch")
    ref = data.manifest()["plans"][str(seed)]
    plan = data.training_plan(seed, 600000)
    cut, joint = ref["warm"][0], ref["end"][0]
    end = joint + (joint-cut)
    if len(plan) < end or train.plan_digest(plan[:joint]) != ref["sha256"]:
        raise ValueError("Invalid prefix")
    plan = plan[:end]
    ids, a, b, y, w = zip(*plan, strict=True)
    ci, pi = [np.r_[0, np.cumsum(list(map(len, x)))] for x in (ids, y)]
    path = PLAN / f"{seed}.npz"
    with path.open("wb") as f:
        np.savez_compressed(f, ci=ci, pi=pi, ids=np.concatenate(ids).astype(np.int64),
                            a=np.concatenate(a).astype(np.uint8), b=np.concatenate(b).astype(np.uint8),
                            y=np.concatenate(y), w=np.concatenate(w))
    digest = train.plan_digest(plan)
    if train.plan_digest(unpack(path)) != digest:
        raise ValueError("Training labels or weights changed in transit")
    if [int(pi[cut]), int(pi[joint])] != [ref["warm"][1], ref["end"][1]]:
        raise ValueError("Wrong draw counts")
    return dict(steps=[cut, joint, end], views=[int(pi[k]) for k in (cut, joint, end)],
                prefix=ref["sha256"], digest=digest, sha256=train.digest(path))


def main():
    from dcr import cnn_p4_nocap as data
    PLAN.mkdir(parents=True, exist_ok=True)
    info = dict(protocol=PROTOCOL, manifest=train.digest(data.SPLIT_INFO),
                train=data.manifest()["coverage"]["train"]["rows_sha256"], plans={})
    for seed in range(3):
        info["plans"][str(seed)] = export(seed)
        print(seed, info["plans"][str(seed)], flush=True)
    train.dump(PLAN / "plans.json", info)


if __name__ == "__main__":
    main()
