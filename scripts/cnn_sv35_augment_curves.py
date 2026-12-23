"""Matched SV35 train endpoints, validation curves and prediction ensembles.

Run after cnn_sv35_equiv_collect.sh and cnn_sv35_augment_probe.py (one JSONL
per seed). All slopes use the same family folds. No test predictions or labels.
"""
from __future__ import annotations

from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_equiv_summary as audit
from scripts.cnn_sv35_equiv_warm import warm_scores

OUT = audit.ROOT / "curves"
SEEDS = audit.SEEDS
PAIRS = (("M", "MA"), ("H60", "HA"))
MODES = ("raw_mean", "logit_mean")


def read(path):
    return json.loads(path.read_text())


def extension(cv, seed):
    """Recover the three continuations sharing the original H60 and fresh draws."""
    root = audit.p4.RUN_DIR
    parent = audit.study.ROOT / str(seed) / "H60"
    archive = read(parent / "result.json")
    audit.require(archive, parent, protocol=audit.p4.PROTOCOL, seed=seed, arm="H60")
    sha, baseline = archive["checkpoint_sha256"], archive["views"]
    folders = {"fixed": root / "seeds" / str(seed) / "fresh",
               "anneal": root / "seeds/lr" / str(seed) / "anneal",
               "restart": root / "seedmerge/continue" / f"solo{seed}"}
    draws = set()
    for code, folder in folders.items():
        row = read(folder / "result.json")
        cfg = row["config"]
        audit.require(cfg, folder, seed=seed,
                      arm={"fixed": "fresh", "anneal": "anneal", "restart": "solo"}[code])
        if code == "restart":
            audit.require(cfg, folder, source={str(seed): sha}, recipe="joint-lower-restart",
                          protocol=audit.p4.PROTOCOL)
        else:
            audit.require(cfg, folder, checkpoint=sha, views=baseline, source=archive["schedule_sha256"])
        draws.add((cfg["sha"], cfg["steps"], tuple(cfg["intermediate"]), cfg["additional"]))
        if len(draws) != 1 or len(cfg["intermediate"]) != 3:
            raise ValueError(f"Different continuation steps at {folder}")
        checkpoints = [f"step{i}/" for i in cfg["intermediate"]] + [""]
        for k, rel in zip((35, 40, 45, 50), checkpoints, strict=True):
            csv = rel + "val_scores.csv"
            if audit._sha(folder / csv) != row["files"][csv]:
                raise ValueError(f"Corrupt validation data at {folder / csv}")
            yield code, k, cv.read_scores(folder / csv), baseline + cfg["additional"]


def evaluate(cv, scores):
    """All scores in a group correspond to the same three pre-specified seeds."""
    ds = cv.val

    def avg(loss):
        return float(np.average(loss, weights=ds.weight))

    def crossfit(x):
        result = cv.crossfit(x, by="family", include_length=False)
        return result["global_beta"] * (x[ds.ib] - x[ds.ia])

    def nll(z):
        return np.logaddexp(0., z) - z * ds.y

    curves, cache = {}, {}
    for code, stages in scores.items():
        for k, members in stages.items():
            values = [members[s] for s in SEEDS]
            logits = [crossfit(x) for x in values]
            losses = [nll(z) for z in logits]
            loss = dict(single=np.mean(losses, axis=0),
                        raw_mean=nll(crossfit(np.mean(values, axis=0))),
                        logit_mean=nll(np.mean(logits, axis=0)))
            curves.setdefault(code, {})[k] = dict(
                by_seed=list(map(avg, losses)), **{a: avg(x) for a, x in loss.items()})
            if k == 30:
                cache[code] = (values, logits, loss)

    paired, pool = {}, {}
    for orig, aug in PAIRS:
        contrast = f"{aug}-{orig}"
        comparisons = {}
        for mode in ("single", *MODES):
            delta = cache[aug][2][mode] - cache[orig][2][mode]
            comparisons[mode] = delta
        names = [(name, "zero") for name in comparisons]
        differences = dict(comparisons, zero=np.zeros_like(ds.weight))
        ci = audit.study.account_intervals(ds.account, ds.weight, differences, names, audit.study.DRAWS)
        loo = audit.study.leave_family(cv.family[ds.ia], cv.family[ds.ib], ds.weight, differences, names)
        paired[contrast] = {
            name: dict(delta=avg(v), account95=ci[name+"-zero"], leave_family=loo[name+"-zero"],
                       duration={cell: float(np.average(v[cv.masks[cell]], weights=ds.weight[cv.masks[cell]]))
                                 for cell in audit.study.CELLS})
            for name, v in comparisons.items()}

        def combine(members):
            raw, z = [np.mean([cache[a][j][s] for a, s in members], axis=0) for j in (0, 1)]
            return dict(raw_mean=avg(nll(crossfit(raw))), logit_mean=avg(nll(z)))

        sizes = {}
        for code in (orig, aug):
            two = {"".join(map(str, pair)): combine([(code, s) for s in pair])
                   for pair in combinations(SEEDS, 2)}
            row = curves[code][30]
            sizes[code] = {mode: [row["single"], float(np.mean([t[mode] for t in two.values()])), row[mode]]
                           for mode in MODES}
            sizes[code]["pairs"] = two
        mixed = {}
        for key in map("".join, product("01", repeat=3)):
            mixed[key] = combine([(aug if bit == "1" else orig, s) for s, bit in enumerate(key)])
        for code, key in ((orig, "000"), (aug, "111")):
            for mode in MODES:
                np.testing.assert_allclose(mixed[key][mode], curves[code][30][mode], atol=1e-12, rtol=0)
        swaps = {mode: [mixed[k[:i]+"1"+k[i+1:]][mode] - v[mode]
                        for k, v in mixed.items() for i, bit in enumerate(k) if bit == "0"]
                 for mode in MODES}
        six = combine([(code, s) for code in (orig, aug) for s in SEEDS])
        pool[contrast] = dict(sizes=sizes, mixed=mixed, swaps=swaps, six=six)
    return dict(val=curves, paired=paired, ensemble=pool)


def training():
    runs, probes = {}, {}
    for seed in SEEDS:
        records = [json.loads(line) for line in (OUT / f"probe{seed}.jsonl").read_text().splitlines()]
        expected = {(a, b) for group in PAIRS for a in group for b in ("warm", "joint")}
        if len(records) != len(expected) or {(r["code"], r["stage"]) for r in records} != expected:
            raise ValueError(f"Missing training probe, seed {seed}")
        for row in records:
            code, stage = row["code"], row["stage"]
            warm = stage == "warm"
            k = 10 if warm else 30
            if code in audit.AUGMENTED:
                src = audit.ROOT / code / str(seed) / stage
            else:
                arm = "S" if warm and code == "H60" else code
                src = audit.study.ROOT / str(seed) / arm / ("warm" if warm else "")
                points = read(src / "result.json")["probes"]
                np.testing.assert_allclose(row["first256"], points[-1]["loss"], rtol=0, atol=2e-6)
                for p in points:
                    if not warm and p["views"] < 110000:
                        continue
                    probes.setdefault(code, {}).setdefault(round(p["views"]/10000), []).append(p["loss"])
            views = audit.p4.manifest()["plans"][str(seed)]["warm" if warm else "end"][1]
            audit.require(row, src, seed=seed, pairs=4920549, views=views, sha=audit._sha(src / "final.pt"))
            runs.setdefault(code, {}).setdefault(k, {})[seed] = row
    means = {code: {k: {field: float(np.mean([s[field] for s in values.values()]))
                        for field in ("train", "seen", "first256")}
                    for k, values in stages.items()} for code, stages in runs.items()}
    if not all(len(values) == 3 for stages in probes.values() for values in stages.values()):
        raise ValueError("Bad baseline probe count")
    return dict(endpoints=means, by_seed=runs, original_probe={
        code: {k: float(np.mean(v)) for k, v in stages.items()} for code, stages in probes.items()})


def main():
    cv = audit.CalibrationCV()
    scores, totals = {}, {}
    ref = read(audit.ROOT / "summary.json")["full"]
    for seed in SEEDS:
        for orig, aug in PAIRS:
            for code in (orig, aug):
                pair = scores.setdefault(code, {10: {}, 30: {}})
                pair[10][seed] = warm_scores(cv, "S" if code == "H60" else code, seed)
                pair[30][seed] = audit.endpoint(cv, audit.ROOT, code, seed)
        for code, k, values, total in extension(cv, seed):
            scores.setdefault(code, {}).setdefault(k, {})[seed] = values
            totals[seed] = total
    report = evaluate(cv, scores)
    for code in ("M", "MA", "H60", "HA"):
        row, refrow = report["val"][code][30], ref["models"][code]
        np.testing.assert_allclose([row["single"], row["raw_mean"], row["logit_mean"]],
                                   [refrow["oof"], refrow["score_avg_refit"], refrow["oof_mean"]],
                                   rtol=0, atol=1e-12)
    report.update(continuation_totals=totals, val_pairs=len(cv.val.y), protocol=audit.p4.PROTOCOL)
    report["train"] = training()
    (OUT / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, stages in report["val"].items():
        for k, row in stages.items():
            print(name, k, *(f"{row[t]:.6f}" for t in ("single", *MODES)))


if __name__ == "__main__":
    main()
