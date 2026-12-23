"""Make anonymous S24 warmups locally. Pin unchanged L1 joint and D.bt extension."""

import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_s24_preview as sim, cnn_sv35_factor_train as factor

p = sim.proposal
OUT = p.p4.RUN_DIR / "gap_order/S24/plans"


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    _, rows, _, _, _, table, pol, scores = p.inputs()
    meta = dict(
        protocol=p.p4.PROTOCOL,
        train=p.clean.manifest()["train"],
        recipe="S24",
        band=[2, 4],
        ha50=p.clean.manifest()["ha50"],
        source=p.train.digest(__file__),
        preview=p.train.digest(sim.__file__),
        factor=p.train.digest(factor.__file__),
        plans={},
    )
    for seed in range(3):
        ref, original = sim.lam.checked_plan("L1", seed)
        _, suffix, ext = factor.checked_plan("D", seed)
        assert suffix["parent"]["digest"] == ref["digest"]
        cut = ref["steps"][0]
        pairs = sim.sampled_pairs(
            sim.fresh_groups(rows, table, pol, seed), rows, scores
        )
        warm = []
        for ids, i, j, y, w in sim.refill([len(x[3]) for x in original[:cut]], pairs):
            d = np.array([scores[t] for t in ids])
            gap = abs(d[i] - d[j])
            assert np.all((gap >= 2) & (gap < 4)) and len(ids) <= 256
            warm.append(
                (list(map(int, ids)), i, j, y.astype(np.float32), w.astype(np.float32))
            )
        path = OUT / f"{seed}.npz"
        entry = p.base.save(path, warm, [cut])
        combined = warm + original[cut:]
        full = combined + ext
        baseline = p.read(p.p4.RUN_DIR / f"factor50/D/bt/{seed}/result.json")["config"]
        assert (
            baseline["parent_schedule"] == ref["digest"]
            and baseline["plan"] == suffix["digest"]
        )
        assert sum(len(v[3]) for v in full) == baseline["total_views"]
        entry.update(
            prefix=p.info(combined, ref["steps"]),
            joint=p.train.plan_digest(original[cut:]),
            baseline=ref["digest"],
            extension=suffix["digest"],
            steps50=len(full),
            total=baseline["total_views"],
            through=p.train.plan_digest(full),
        )
        meta["plans"][str(seed)] = entry
        print(seed, entry, flush=True)
    p.train.dump(OUT / "plans.json", meta)


if __name__ == "__main__":
    main()
