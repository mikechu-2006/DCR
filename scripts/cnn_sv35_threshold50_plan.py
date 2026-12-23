"""Replay the original Old50 prefixes locally. Export per-pair squared thresholds only."""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_midtrain_plan as mid, cnn_sv35_old90_train as old

ROOT = old.p4.RUN_DIR / "threshold50"


def main():
    os.umask(0o077)
    out = ROOT / "plans"
    out.mkdir(parents=True, exist_ok=True)
    meta = old.job.read(old.MANIFEST)
    rows = old.p4.load_records("train")
    assert old.p4.rows_hash(rows) == meta["train"]
    rows = rows.sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    for s in range(3):
        ref = meta["plans"][str(s)]
        draws, delta = mid.replay(rows, s, 0, ref["steps"][-1])
        assert old.train.plan_digest(draws) == ref["digest"]
        assert delta.shape == (ref["views"][-1],) and np.all((delta >= .01) & (delta <= 1))
        stages = {}
        for stage in old.exp.STAGES:
            variant = "V" if stage == "extension" else "B"
            path = old.ROOT / variant / str(s)
            if variant == "B":
                path /= stage
            row = old.job.read(path / "result.json")
            cfg = row["config"]
            assert old.job.check(path, cfg) and cfg["schedule"] == ref["digest"]
            i = cfg["offset"]
            assert old.train.plan_digest(draws[i:i+cfg["steps"]]) == cfg["plan"]
            stages[stage] = dict(config=cfg, model=row["files"]["final.pt"], state=row["state"])
        path = out / f"{s}.npy"
        np.save(path, delta, allow_pickle=False)
        info = dict(seed=s, plan=ref["digest"], stages=stages, mapping=mid.MAPPING,
                    sha256=old.train.digest(path), source=old.train.digest(__file__),
                    replay=old.train.digest(mid.__file__), manifest=old.train.digest(old.MANIFEST))
        old.train.dump(out / f"{s}.json", info)
        print(s, len(delta), info["sha256"], flush=True)


if __name__ == "__main__":
    main()
