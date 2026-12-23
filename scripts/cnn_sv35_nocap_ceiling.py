"""Explain no-ceiling ensemble results with the new validation fits held fixed.

Run scripts/cnn_sv35_nocap_eval.py first with the same arms. This report uses the
unchanged full test labels. Any inferred raw ACC is a diagnostic only.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_nocap as p4  # noqa: E402
from scripts import cnn_sv35_nocap_eval as ev  # noqa: E402

CAP = np.log1p(-.995)
TOLERANCE = .005
BINS = ("old", "one_high", "two_high")


def infer(rows, notes):
    """In units of 50 points, including a pseudo-250 adds one lost unit."""
    n = rows.beatmap_id.map(notes).to_numpy(np.int64)
    loss = rows.loss.to_numpy(float)
    if not np.all(n > 0) or not np.isfinite(loss).all():
        raise ValueError("Invalid count or score")
    units = 6*(n+1)*np.exp(loss) - 1
    nearest = np.rint(units).astype(np.int64)
    possible = (abs(units-nearest) < TOLERANCE) & (nearest >= 0) & (nearest <= 6*n)
    return dict(notes=n, units=nearest, plausible=possible, perfect=possible & (nearest == 0),
                high=loss < CAP)


def record_stats(rows, notes):
    """Count disjoint groups without materializing training pairs."""
    raw = infer(rows, notes)
    by = rows.player_id

    def sizes(field):
        return pd.Series(field, index=by.index).groupby(by).sum()

    n = rows.groupby("player_id").size()
    high, perfect = sizes(raw["high"]), sizes(raw["perfect"])
    low = n-high
    w = 2./(n[n > 1]-1)

    def choose2(x):
        return x*(x-1)//2

    pairs = {"all": choose2(n), "old": choose2(low), "one_high": low*high,
             "two_high": choose2(high), "both_perfect": choose2(perfect)}
    total = n[n > 1].sum()
    groups = {key: dict(pairs=int(count.sum()), share=float((count*w).sum()/total))
              for key, count in pairs.items()}
    return dict(records=len(rows), high=int(raw["high"].sum()), perfect=int(raw["perfect"].sum()),
                incompatible=int((~raw["plausible"]).sum()), groups=groups)


def partition(ds, notes):
    """Check record-level anchors against all comparison arrays, including orientation."""
    rows = ds.rows
    blocks = [idx[np.array(np.triu_indices(len(idx), 1))] for idx in
              rows.groupby("player_id", sort=False).indices.values() if len(idx) > 1]
    a, b = np.concatenate(blocks, axis=1)
    ids = rows.beatmap_id.map(ds.pos).to_numpy()
    np.testing.assert_array_equal(ids[a], ds.ia)
    np.testing.assert_array_equal(ids[b], ds.ib)
    loss = rows.loss.to_numpy(float)
    direction = np.sign(loss[b]-loss[a])
    np.testing.assert_array_equal(.5 + .5*direction, ds.y)
    fields = infer(rows, notes)
    high, perfect = fields["high"], fields["perfect"]
    n, units = fields["notes"], fields["units"]
    ok = fields["plausible"][a] & fields["plausible"][b]
    # Compare inferred unshifted ratios by exact integer cross products.
    unshifted = np.sign(units[b]*n[a]-units[a]*n[b])
    both = perfect[a] & perfect[b]
    np.testing.assert_array_equal(direction[both], np.sign(n[a][both]-n[b][both]))
    high_pair = high[a] & high[b]
    groups = dict(all=np.ones(len(a), bool), old=~high[a] & ~high[b], one_high=high[a] ^ high[b],
                  two_high=high_pair, both_perfect=both, two_high_perfect=high_pair & both,
                  two_high_other=high_pair & ~both)
    diagnostics = dict(ties=direction == 0, incompatible=~ok,
                       tie_without_smoothing=ok & (unshifted == 0) & (direction != 0),
                       tie_only_with_smoothing=ok & (unshifted != 0) & (direction == 0),
                       flipped_without_smoothing=ok & (unshifted * direction < 0))
    return {name: mask for name, mask in groups.items() if mask.any()}, diagnostics


def breakdown(ds, scores, params, notes, expected=None, draws=0):
    masks, diagnostic = partition(ds, notes)
    # Keep the old ensemble's gap bins fixed even if a new network changes a pair's order.
    tail = np.abs(ev.oriented(ds, scores["O"]["ensemble"])) >= 6.
    changed = (diagnostic["tie_without_smoothing"] | diagnostic["flipped_without_smoothing"]
               | diagnostic["tie_only_with_smoothing"])
    masks.update({k: v for k, v in {"unchanged": ~changed & ~diagnostic["incompatible"],
                                     "changed": changed, "ge6": tail,
                                     "ge6_changed": tail & changed,
                                     "ge6_unchanged": tail & ~changed & ~diagnostic["incompatible"]}.items()
                  if v.any()})
    w, total = ds.weight, ds.weight.sum()
    values = {}
    for arm, raw in scores.items():
        diff = ev.oriented(ds, raw["ensemble"])
        rows = ev.losses(diff, ds.y, params[arm]["ensemble"])
        for key in ("bt", "sat", "acc"):
            values[f"{arm}.{key}"] = rows[key]
        values[f"{arm}.hit_half"] = .5 + np.sign(diff)*(ds.y-.5)
    contrasts = [(f"{arm}.sat", f"{arm}.bt") for arm in scores]
    contrasts += [(f"{arm}.{link}", f"O.{link}") for arm in scores if arm != "O" for link in ("bt", "sat", "acc")]
    contrasts += [(f"{arm}.sat", "O.bt") for arm in scores if arm != "O"]
    contrasts += [(f"{a}.sat", f"{b}.sat") for a, b in
                  (("B", "A"), ("C", "A"), ("R", "B"), ("U", "A"), ("U", "Ud"),
                   ("V", "B"), ("V", "Vd"))
                  if a in scores and b in scores]
    report = {}
    for group, take in masks.items():
        weight = w[take]
        mass = weight.sum()
        share = float(mass/total)
        means = {k: float(weight @ v[take] / mass) for k, v in values.items()}
        ci = {}
        if draws:
            ci = ev.ha.study.account_intervals(ds.account[take], weight, {k: v[take] for k, v in values.items()},
                                               contrasts, draws)
        changes = {}
        for left, right in contrasts:
            name = left + "-" + right
            delta = means[left]-means[right]
            changes[name] = dict(delta=delta, contribution=share*delta, account95=ci.get(name))
        report[group] = dict(pairs=int(take.sum()), share=share, accounts=len(np.unique(ds.account[take])),
                             metrics=means, contrasts=changes,
                             labels={k: dict(count=int((v & take).sum()), share=float(weight @ v[take]/mass))
                                     for k, v in diagnostic.items()})
    for key, full in report["all"]["metrics"].items():
        if expected is not None and not key.endswith(".hit_half"):
            np.testing.assert_allclose(full, expected[key], atol=1e-12, rtol=0)
        part = sum(report[k]["share"]*report[k]["metrics"][key] for k in BINS if k in report)
        np.testing.assert_allclose(part, full, atol=1e-12, rtol=0)
    for key, row in report["all"]["contrasts"].items():
        part = sum(report[k]["contrasts"][key]["contribution"] for k in BINS if k in report)
        np.testing.assert_allclose(part, row["delta"], atol=1e-12, rtol=0)
    return report


def run(arms, root=ev.ROOT):
    if len(set(arms)) != len(arms) or "O" not in arms or set(arms)-set(ev.ARMS):
        raise ValueError("Specify O and a subset of the complete arms")
    arms = [a for a in ev.ARMS if a in arms]
    folder = root / "eval" / "".join(arms)
    fit = ev.ha.ext.read(folder / "val_fit.json")
    test = ev.ha.ext.read(folder / "heldout.json")
    if (fit["arms"] != arms or test["arms"] != arms or
            fit["manifests"]["new"] != ev.ha.ext.sha(p4.SPLIT_INFO) or
            test["val_sha256"] != ev.ha.ext.sha(folder / "val_fit.json")):
        raise ValueError("Stale calibration or test results")
    ds = p4.evaluation("test")
    block = test["tests"]["new"]["full"]
    scores, hashes = ev.load_scores(ds, p4.ChartCache().frames, arms, root)
    if block["files"] != hashes:
        raise ValueError("Test scores do not match heldout.json")
    params = fit["calibration"]["new"]["full"]["parameters"]
    expected = block["calibrated"]["new"]["ensemble"]["all"]["metrics"]
    notes = p4.chart_table().notes
    report = breakdown(ds, scores, params, notes, expected, test["draws"])
    counts = {split: record_stats(p4.load_records(split), notes) for split in p4.PARTS}
    for k, target in counts["test"]["groups"].items():
        if report[k]["pairs"] != target["pairs"]:
            raise ValueError(f"Unexpected group size: {k}")
        np.testing.assert_allclose(report[k]["share"], target["share"], rtol=0, atol=1e-12)
    out = dict(arms=arms, protocol=p4.PROTOCOL, draws=test["draws"], heldout_sha256=ev.ha.ext.sha(folder / "heldout.json"),
               unit_tolerance=TOLERANCE, coverage=counts, ensemble=report)
    ev.write(folder / "ceiling.json", out)
    for k, row in report.items():
        print(k, row["pairs"], round(row["share"], 6), {a: tuple(round(row["metrics"][a+"."+m], 6)
              for m in ("acc", "bt", "sat")) for a in scores}, flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ev.ARMS)
    run(parser.parse_args().arms or ev.available())
