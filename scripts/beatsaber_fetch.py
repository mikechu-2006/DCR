"""Fetch only chart JSON from BeatLeader's per-hash directory, never media."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from urllib.parse import quote
import zipfile

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.beatsaber_preflight import SHA256, blocks  # noqa: E402

LOCAL = threading.local()
ROOT = Path("data/raw/beatsaber")
MAX = 128 * 1024 * 1024


def catalog(dump):
    with dump.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SHA256:
            raise ValueError("Unknown score snapshot")
    with zipfile.ZipFile(dump) as z, z.open(z.infolist()[0]) as f:
        maps = next(blocks(f))
    index = defaultdict(dict)
    for m in maps:
        if m["ModeName"] == "Standard":
            h = m["Hash"].lower()
            assert re.fullmatch("[a-f0-9]{40}", h)
            index[h][str(m["Id"])] = m["DifficultyName"]
    return index


def filename(name):
    name = name.lower()
    if not re.fullmatch(r"[^/\\:\x00-\x1f]{1,160}\.(?:dat|json)", name):
        raise ValueError("Invalid chart file name")
    return name


def entries(info):
    if "difficultyBeatmaps" in info:
        for d in info["difficultyBeatmaps"]:
            yield (
                d["characteristic"],
                d["difficulty"],
                filename(d["beatmapDataFilename"]),
            )
    else:
        for s in info["_difficultyBeatmapSets"]:
            for d in s["_difficultyBeatmaps"]:
                yield (
                    s["_beatmapCharacteristicName"],
                    d["_difficulty"],
                    filename(d["_beatmapFilename"]),
                )


def get(folder, name, remote):
    path = folder / filename(name)
    if path.exists():
        return path.read_bytes()
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.headers.update(
            {"User-Agent": "DCR-BeatSaberResearch/0.1 (chart metadata only)"}
        )
    if not re.fullmatch(
        r"(?:info|audiodata|[A-Za-z0-9]+/(?:Easy|Normal|Hard|Expert|ExpertPlus))\.dat",
        remote,
    ):
        raise ValueError("Unsupported characteristic or difficulty")
    url = f"https://cdn.maps.beatleader.com/{folder.name}/{quote(remote)}"
    with LOCAL.session.get(
        url, timeout=(8, 18), stream=True, allow_redirects=False
    ) as r:
        if r.status_code == 429:
            time.sleep(min(120, max(5, int(r.headers.get("Retry-After", "30")))))
        if r.status_code != 200:
            raise ValueError(f"HTTP {r.status_code}: {name}")
        if int(r.headers.get("Content-Length", 0)) > MAX or r.headers.get(
            "Content-Type", ""
        ).startswith(("audio/", "video/")):
            raise ValueError("Invalid chart response")
        result = bytearray()
        for part in r.iter_content(65536):
            result.extend(part)
            if len(result) > MAX:
                raise ValueError("Oversized file")
        if not result.decode("utf-8-sig").lstrip().startswith("{"):
            raise ValueError("Expected JSON")
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(result)
    tmp.replace(path)
    return result


def fetch(h):
    folder = ROOT / h
    folder.mkdir(exist_ok=True)
    try:
        data = get(folder, "info.dat", "info.dat")
        info = json.loads(data)
        sha = hashlib.sha1(data)
        if "difficultyBeatmaps" in info:
            timing = get(
                folder, filename(info["audio"]["audioDataFilename"]), "audiodata.dat"
            )
            sha.update(timing)
        for mode, diff, name in entries(info):
            sha.update(get(folder, name, f"{mode}/{diff}.dat"))
        return "ok" if sha.hexdigest() == h else "hash_mismatch"
    except (ValueError, KeyError, TypeError, requests.RequestException) as e:
        return str(e)[:180]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    maps = catalog(args.dump)
    ROOT.mkdir(exist_ok=True, parents=True)
    names = sorted(maps)
    random.Random(27).shuffle(names)
    (ROOT / "boards.json").write_text(json.dumps({h: maps[h] for h in names}, indent=2))
    counts = Counter()
    start = time.monotonic()
    with (ROOT / "fetch.jsonl").open("a") as out, ThreadPoolExecutor(
        args.workers
    ) as pool:
        jobs = {pool.submit(fetch, h): h for h in names[: args.limit]}
        for i, f in enumerate(as_completed(jobs), 1):
            status = f.result()
            counts[status.split(":")[0]] += 1
            print(json.dumps([jobs[f], status]), file=out, flush=True)
            if i < 4 or i % 40 == 0 or i == len(jobs):
                print(
                    i,
                    round(time.monotonic() - start, 1),
                    counts.most_common(6),
                    flush=True,
                )


if __name__ == "__main__":
    main()
