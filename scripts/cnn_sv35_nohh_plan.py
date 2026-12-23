"""NoHH training only. Reuse the audited >90% records and Combo92's HH sampler."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_nocap as nc, cnn_p4 as p4, cnn_history_train as train
from scripts import cnn_sv35_combo92_data as sampler

PROTOCOL = "cnn_p4_fixed180_nohh_s1_sv35"
ROOT = p4.RUN_DIR / "nohh"
PLAN = ROOT / "plans"


def records():
    rows = nc.load_records("train")
    old = p4.load_records("train")
    loss = rows.loss.to_numpy(float)
    assert np.all(loss < np.log1p(-.90))
    high = loss < np.log1p(-.995)
    pd.testing.assert_frame_equal(rows[~high].reset_index(drop=True), old, check_exact=True)
    rows = rows.assign(high=high)
    n, h = rows.groupby("player_id").high.agg(["size", "sum"]).to_numpy().T
    full = n*(n-1)//2
    forbidden = h*(h-1)//2
    kept = full-forbidden
    p = rows.loss.astype(float).le(np.log1p(-.965)).groupby(rows.player_id).sum().to_numpy()
    counts = dict(records=len(rows), high=int(high.sum()), pairs=int(kept.sum()),
                  excluded_hh=int(forbidden.sum()), dan=int((p*(n-p)).sum()),
                  mass=float((2*kept/np.maximum(n-1, 1)).sum()), active_periods=int((kept>0).sum()))
    assert counts["pairs"] == 7608061 and counts["dan"] == 2067162
    assert int(full.sum()) == nc.manifest()["coverage"]["train"]["pairs"]
    assert int(((n-h)*(n-h-1)//2).sum()) == p4.manifest()["coverage"]["train"]["pairs"]
    return rows, counts


def main():
    os.umask(0o077)
    rows, counts = records()
    PLAN.mkdir(parents=True, exist_ok=True)
    manifest = ROOT/"manifest.json"
    train.dump(manifest, dict(protocol=PROTOCOL, parent=nc.PROTOCOL, parent_sha=train.digest(nc.SPLIT_INFO),
                             floor_exclusive=.90, cap_pair_only=.995, coverage=counts, removed_periods=0,
                             plan_source=train.digest(__file__), sampler=train.digest(sampler.__file__)))
    print(counts, flush=True)
    plans = {}
    for seed in range(3):
        with patch.object(sampler, "PLAN", PLAN), patch.object(sampler, "SEED", seed):
            ref = sampler.export(rows)
        plans[str(seed)] = ref
        print(seed, ref, flush=True)
    train.dump(PLAN/"plans.json", dict(protocol=PROTOCOL, manifest=train.digest(manifest),
               train=p4.rows_hash(rows), plans=plans))


if __name__ == "__main__":
    main()
