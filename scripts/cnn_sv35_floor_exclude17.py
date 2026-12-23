"""Sensitivity only. Freeze the 17 accounts at the original cutoff, then exclude every window."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_floor as f

OUT = f.OUT.with_name("floor_exclude17.json")
CUTS = [c for c in f.FLOORS if c <= 93]
MODES = ("a995", "high", "paired", "hybrid")


def exclude(rows, scores):
    _, old = f.rule(rows, f.far_pairs(rows, scores), "a995", 90)
    excluded = set(old.loc[old.rev == 1, "account"])
    mask = rows.player_id_base.isin(excluded)
    return rows.loc[~mask].reset_index(drop=True), excluded, old


def main():
    scores, hashes = f.val_source()
    ref = json.loads(f.OUT.read_text())
    if hashes != ref["ha50"] or f.gap.ha.ext.sha(f.gap.RAW) != ref["step0_sha256"]:
        raise ValueError("Input drift")
    rows = f.bounds.restore("val")
    kept, excluded, old = exclude(rows, scores)
    assert len(old) == 904 and old.rev.sum() == 107 and len(excluded) == 17
    assert not set(kept.player_id_base) & excluded
    train = f.p4.load_records("train")
    assert not set(train.player_id_base) & excluded
    base = f.p4.load_records("val")
    left = base.loc[~base.player_id_base.isin(excluded)]
    sizes = left.groupby("player_id").size()
    detail = dict(
        before_accounts=base.player_id_base.nunique(),
        after_accounts=left.player_id_base.nunique(),
        removed_windows=base.player_id.nunique() - left.player_id.nunique(),
        before_records=len(base),
        after_records=len(left),
        removed_accounts=len(excluded),
        removed_far_pairs=int(old.account.isin(excluded).sum()),
        train_overlap=0,
    )
    report = dict(ha50=hashes, step0_sha256=ref["step0_sha256"], selection=detail, results={})
    pairs = f.far_pairs(kept, scores, min_gap=3)
    full = f.far_pairs(rows, scores)
    for mode in MODES:
        results = report["results"][mode] = {}
        anchors = {}
        for t in CUTS:
            rec, tail = f.rule(kept, pairs[pairs.gap >= 6], mode, t)
            _, unfiltered = f.rule(rows, full, mode, t)
            expected = unfiltered[~unfiltered.account.isin(excluded)]
            for key in ("account", "rev", "gap", "w"):
                np.testing.assert_allclose(np.sort(tail[key]), np.sort(expected[key]))
            if mode == "a995" and t == 90:
                assert rec["pairs"] == int((sizes * (sizes - 1) // 2).sum())
            train_ref = ref["train"]["sweep"][mode][str(t)]
            rec["train_unchanged"] = dict(
                pairs=train_ref["pairs"], dan=train_ref["dan"], per10k_draws=train_ref["per10k_draws"]
            )
            _, mid = f.rule(kept, pairs[pairs.gap < 6], mode, t)
            rec["intermediate"] = {}
            for name, lo, hi in (("3-6", 3, 6), ("3-4", 3, 4), ("4-5", 4, 5), ("5-6", 5, 6)):
                z = mid[(mid.gap >= lo) & (mid.gap < hi)]
                r = f.gap.describe(z)
                if t == 90:
                    anchors[name] = z
                elif name == "3-6":
                    r["change"] = f.gap.contrast(anchors[name], z)
                rec["intermediate"][name] = r
            results[str(t)] = rec
            print(
                mode,
                t,
                rec["pairs"],
                rec["dan"],
                rec["far"]["pairs"],
                rec["far"]["reversals"],
                rec["far"]["reversed_accounts"],
                round(100 * rec["far"]["rate"], 4),
                [
                    (v["pairs"], v["reversals"], round(v["rate"] * 100, 3))
                    for v in rec["intermediate"].values()
                ],
                flush=True,
            )
    print(detail)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
