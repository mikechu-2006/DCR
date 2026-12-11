#!/usr/bin/env python3
"""Check the report's chart revisions and recover matching files from osu! archives."""

import argparse
from collections import defaultdict
from hashlib import md5
from pathlib import Path
import tarfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def digest(body):
    return md5(body, usedforsecurity=False).hexdigest()


def audit(manifest, cache):
    missing = []
    revised = []
    for beatmap_id, checksum in manifest.itertuples(index=False, name=None):
        path = cache / f"{beatmap_id}.osu"
        if not path.is_file():
            missing.append((beatmap_id, checksum))
        elif digest(path.read_bytes()) != checksum:
            revised.append((beatmap_id, checksum))
    return missing, revised


def restore(archive, pending, cache):
    # Use the content hash so the archive can store any filename layout.
    with tarfile.open(archive, "r|*") as source:
        for member in source:
            if not pending:
                break
            if not member.isfile():
                continue
            with source.extractfile(member) as entry:
                prefix = entry.read(128)
                if not prefix.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"osu file format"):
                    continue
                body = prefix + entry.read()
            for beatmap_id in pending.pop(digest(body), ()):
                target = cache / f"{beatmap_id}.osu"
                temporary = target.with_suffix(".download")
                temporary.write_bytes(body)
                temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/report_charts.csv.gz")
    parser.add_argument("--osu-dir", type=Path, default=ROOT / "data/osu_cache")
    parser.add_argument("--archive", action="append", type=Path, default=[])
    parser.add_argument("--allow-revised", action="store_true")
    parser.add_argument("--unresolved", type=Path, help="Write missing and revised IDs as a fetch manifest")
    args = parser.parse_args()
    args.osu_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest, usecols=["beatmap_id", "checksum"])
    missing, revised = audit(manifest, args.osu_dir)
    if args.archive:
        pending = defaultdict(list)
        for beatmap_id, checksum in missing + revised:
            pending[checksum].append(beatmap_id)
        for archive in args.archive:
            if pending:
                restore(archive, pending, args.osu_dir)
        missing, revised = audit(manifest, args.osu_dir)
    exact = len(manifest) - len(missing) - len(revised)
    print(f"{exact}/{len(manifest)} exact chart files, {len(missing)} missing, {len(revised)} revised")
    if args.unresolved:
        args.unresolved.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(missing + revised, columns=["beatmap_id", "checksum"]).to_csv(
            args.unresolved, index=False,
        )
    if missing or (revised and not args.allow_revised):
        raise SystemExit("Recover the listed chart files before training. See docs/reproduction.md.")


if __name__ == "__main__":
    main()
