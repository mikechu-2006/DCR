"""Score the segment-trained model on the untouched whole-chart validation task."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scripts import beatsaber_njs192_validate as old
from scripts.beatsaber_segment_train import MANIFEST, MODEL, SOURCES
from scripts.beatsaber_njs_train import write_json

TARGET = old.TARGET.parent / "segment20_900k"
DATA = old.DATA.parent / "segment20_900k"


def evaluate(folder):
    seed = folder / "seed0"
    parent, summary, val = old.inputs(old.DATA, old.PILOT, old.BASE_DATA)
    reference = old.read(old.TARGET / "validation.json")
    cfg = old.read(seed / "config.json")
    manifest = old.read(DATA / "manifest.json")
    if (
        old.digest(DATA / "manifest.json") != MANIFEST
        or not reference["complete"]
        or reference["validation"] != summary
        or reference["manifest_sha256"] != manifest["baseline_manifest_sha256"]
    ):
        raise ValueError("Incompatible data")
    for name, sha in manifest["files"].items():
        if old.digest(DATA / name) != sha:
            raise ValueError(name)
    for name in ("charts.npz", "njs.npy", "phase_events.npz"):
        if manifest["files"][name] != parent["files"][name]:
            raise ValueError(name)
    base = old.read(old.TARGET / "seed0/config.json")
    expected = dict(
        base,
        model=MODEL,
        manifest_sha256=MANIFEST,
        sources={k: old.digest(old.ROOT / k) for k in SOURCES},
    )
    if cfg != expected or any(
        cfg["sources"][k] != v for k, v in base["sources"].items()
    ):
        raise ValueError("Unexpected protocol or training code")
    points, complete = old.verified_points(seed)
    results = {}
    deltas = {}
    for step, (state_sha, pred_sha) in points.items():
        d, u = old.vectors(seed / f"val_{step}.npz")
        if (np.abs(u) > 0.70001).any() or (step <= cfg["add_scale_after"] and u.any()):
            raise ValueError("Unexpected u")
        stats = old.score(val, d, u, summary["pairs"])
        stats.update(prediction_sha256=pred_sha, state_sha256=state_sha)
        results[str(step)] = stats
        ref = reference["seeds"]["0"][str(step)]
        path = old.TARGET / f"seed0/val_{step}.npz"
        if old.digest(path) != ref["prediction_sha256"]:
            raise ValueError("Reference mismatch")
        if step in (30000, 100000, 300000, 600000, 900000):
            deltas[str(step)] = old.compare(val, (d, u), old.vectors(path), stats, ref)
        deltas.setdefault(str(step), {}).update(
            acc_diff_pp=100 * (stats["acc_record"] - ref["acc_record"]),
            nll_diff=stats["nll"] - ref["nll"],
            rho_diff=stats["spearman_lw"] - ref["spearman_lw"],
        )
    report = dict(
        manifest_sha256=MANIFEST,
        validation=summary,
        protocol=cfg,
        seeds={"0": results},
        complete=complete,
        segment_minus_whole=deltas,
        replay=old.replay_checks(folder, manifest["n_train"], points),
    )
    write_json(folder / "validation.json", report)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--collect")
    args = p.parse_args()
    os.umask(0o077)
    if args.collect:
        # Retain the frozen run's atomic staging and consistency checks.
        original = old.evaluate
        try:
            old.evaluate = evaluate
            report = old.collect(args.collect, TARGET)
        finally:
            old.evaluate = original
    else:
        report = evaluate(TARGET)
    if not report or not report["seeds"]["0"]:
        print("No verified snapshot yet")
        return
    for step, s in report["seeds"]["0"].items():
        diff = report["segment_minus_whole"][step]
        print(
            f"{step}  acc={s['acc_record']:.3%}  rho={s['spearman_lw']:.5f}  NLL={s['nll']:.6f}  vs whole: {diff['acc_diff_pp']:+.3f} pp / {diff['nll_diff']:+.6f} NLL"
        )
    print("complete", report["complete"])


if __name__ == "__main__":
    main()
