#!/usr/bin/env python3
"""Prepare the report's DCR weights and a checksum inventory for a model repository."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
BRANCHES = ("ft16", "ft60", "ft60-selected", "ssl16", "ssl60")


def trained_paths(run):
    manifest = run / "finetune-60/checkpoint_manifest.json"
    if not manifest.is_file():
        raise SystemExit(f"Missing {manifest}. For the original runs, use --historical.")
    snapshots = json.loads(manifest.read_text())
    selected = min((r["val_nll_raw"], k) for k, r in snapshots.items() if k.startswith("views_"))
    encoders = {
        "ssl16": run / "pretrain-16/checkpoints/last.pt",
        "ssl60": run / "pretrain-60/checkpoints/last.pt",
        "ft16": run / "finetune-16/views_300000.pt",
        "ft60": run / "finetune-60/views_300000.pt",
        "ft60-selected": run / f"finetune-60/{selected[1]}.pt",
    }
    heads = {branch: [run / branch / f"head_s{seed}/head_p2.pt" for seed in range(5)] for branch in BRANCHES}
    return encoders, heads


def historical_paths():
    long_runs = ROOT / "runs/fixed180_60s"
    long_results = ROOT / "results/fixed180_60s"
    reference = ROOT / "results/unified/fixed180_a995_s1/d300k_lp/seed_sweep"
    encoders = {
        "ssl16": ROOT / ".tmp_shared/f180/a20d_w.pt",
        "ssl60": long_runs / "pretrain/a20d60/checkpoints/last.pt",
        "ft16": ROOT / "runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt",
        "ft60": long_runs / "train/D300k/s1/views_300000.pt",
        "ft60-selected": long_runs / "train/D300k/s1/views_250000.pt",
    }
    directories = {"ft60": "runs", "ft60-selected": "runs250k", "ssl16": "runs_ssl16", "ssl60": "runs_ssl60"}
    heads = {branch: [long_results / directory / f"head_s{seed}/head_p2.pt" for seed in range(5)]
             for branch, directory in directories.items()}
    heads["ft16"] = [reference / f"random_s{seed}/head_p2.pt" for seed in range(5)]
    return encoders, heads


def sha256(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/report-reproduction")
    parser.add_argument("--historical", action="store_true", help="Collect the original report's checkpoints")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true", help="Prepare a private staging bundle and list missing files")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Use an empty destination: {args.out}")

    encoders, heads = historical_paths() if args.historical else trained_paths(args.run_dir)
    sources = {f"{branch}/encoder.pt": src for branch, src in encoders.items()}
    for branch, paths in heads.items():
        sources.update({f"{branch}/head_s{seed}/head_p2.pt": src for seed, src in enumerate(paths)})
    missing = [name for name, src in sources.items() if not src.is_file()]
    if missing and not args.allow_partial:
        raise SystemExit("Missing report checkpoints:\n" + "\n".join(missing))

    inventory = {"source": "historical report" if args.historical else "retraining run", "files": {}, "missing": missing}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, src in sorted(sources.items()):
        if name in missing:
            continue
        dst = args.out / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        inventory["files"][name] = {"bytes": dst.stat().st_size, "sha256": sha256(dst)}
    (args.out / "manifest.json").write_text(json.dumps(inventory, indent=2) + "\n")
    shutil.copyfile(ROOT / "docs/model-card.md", args.out / "README.md")
    print(f"Packaged {len(inventory['files'])}/{len(sources)} checkpoints in {args.out}")
    for name in missing:
        print(f"Missing {name}")


if __name__ == "__main__":
    main()
