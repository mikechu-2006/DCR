"""Compare segment and whole supervision on identical seen charts and held-out players."""

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import beatsaber_overfit as o
from scripts.beatsaber_segment_validate import DATA, TARGET, old
from scripts.beatsaber_segment_train import MANIFEST


def run(dump):
    train = o.bs.load_pairs(o.DATA, "train")
    val = o.bs.load_pairs(o.DATA, "val")
    n = len(train.boards)
    panel = o.replay_ids(n)
    steps = (200000, 300000, 600000, 900000)
    if old.digest(DATA / "manifest.json") != MANIFEST:
        raise ValueError("Unexpected plan")
    meta = old.read(DATA / "manifest.json")
    for k in ("draws_0.npz", "segments.npz"):
        if old.digest(DATA / k) != meta["files"][k]:
            raise ValueError(k)
    if (
        old.digest(o.DATA / "train.npz") != meta["train_sha256"]
        or old.digest(o.DATA / "val.npz") != meta["val_sha256"]
    ):
        raise ValueError("Split mismatch")
    with np.load(DATA / "segments.npz") as z:
        owner = z["parent"]
    masks = []
    for folder, parents in [(DATA, owner), (old.DATA, np.arange(n))]:
        if (
            old.digest(folder / "draws_0.npz")
            != old.read(folder / "manifest.json")["files"]["draws_0.npz"]
        ):
            raise ValueError("Draw mismatch")
        with np.load(folder / "draws_0.npz") as z:
            i, j = z["i"], z["j"]
            for step in steps:
                masks.append(np.isin(panel, parents[np.r_[i[:step], j[:step]]]))
    mask = np.logical_and.reduce(masks)
    ids = panel[mask]
    assert len(ids) == 505
    _, _, held, _, _ = o.development_rows(dump, train)
    new = o.filtered(held, ids)
    known = o.pair_table(new)
    unseen = o.pair_table(val)
    result = dict(
        charts=len(ids),
        families=len(np.unique(new.families)),
        records=len(new.index),
        periods=len(new.offsets) - 1,
        pairs=len(known[0]),
        times={},
    )
    kc, uc = {}, {}
    for name, folder in [("segment", TARGET), ("whole", old.TARGET)]:
        v = old.read(folder / "validation.json")
        cfg = old.read(folder / "seed0/config.json")
        assert v["complete"] and cfg["manifest_sha256"] == v["manifest_sha256"]
        for t in steps:
            ref = v["seeds"]["0"][str(t)]
            pred, hold, beta = o.read_snapshot(
                folder / "replay",
                0,
                t,
                n,
                panel,
                folder=folder,
                config=cfg,
                expected=ref["prediction_sha256"],
            )
            k = o.score_pair(known, pred[:, mask], beta)[0]
            u = o.score_pair(unseen, hold, beta)[0]
            kc[name, t] = k
            uc[name, t] = u
            ka = float(np.average(k, weights=known[3]))
            ua = float(np.average(u, weights=unseen[3]))
            assert abs(ua - ref["acc_record"]) < 1e-9
            result["times"].setdefault(t, {})[name] = dict(
                known=ka, new=ua, gap_pp=100 * (ka - ua)
            )

    def differences(scores):
        d = {str(t): 100 * (scores["segment", t] - scores["whole", t]) for t in steps}
        d["segment_900k_minus_600k"] = 100 * (
            scores["segment", 900000] - scores["segment", 600000]
        )
        return d

    a = o.acc_bootstrap(new, known, differences(kc), 20261228)
    b = o.acc_bootstrap(val, unseen, differences(uc), 20261227)
    result.update(
        segment_minus_whole_known_pp=o.interval(a),
        segment_minus_whole_new_pp=o.interval(b),
        gap_difference_pp=o.interval({k: a[k] - b[k] for k in a}),
    )
    return result


if __name__ == "__main__":
    report = run(Path(sys.argv[1]))
    (TARGET / "panel505.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
