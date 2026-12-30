"""Build shared, anonymous inputs for the fixed pilot split and NJS comparison."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.beatsaber_charts import standard_difficulty
from dcr.beatsaber_pairs import load_pairs
from scripts.beatsaber_fetch import ROOT, catalog, entries, filename
from scripts.beatsaber_preflight import SHA256

PILOT = Path("data/processed/beatsaber/pilot")
OUT = PILOT.parent / "njs300k"
SEEDS = (0, 1, 2)
# These exact pilot tables bind board order to the original packed chart columns.
PINNED = {
    "train.npz": "985a2b26e3a28f102eaaaf06e0cf567f92a2add28566e13f880e0ae903005bcc",
    "val.npz": "81a00a0bb016981b30e7c93d4981f2d462d6dfdff2e03ab8e34fbcbb31da9f31",
    "worker/charts.npz": "36cba5885ce308fd6871218b5d15750ca7345b185dbe96e29eecee607970be3a",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def package_njs(folder, targets):
    """Verify raw package bytes in the pilot order. Only inspect selected Standard charts."""
    raw = (folder / "info.dat").read_bytes()
    package = hashlib.sha1(raw)
    info = json.loads(raw)
    if "difficultyBeatmaps" in info:
        timing = filename(info["audio"]["audioDataFilename"])
        package.update((folder / timing).read_bytes())
    found = {}
    for mode, difficulty, name in entries(info):
        raw = (folder / name).read_bytes()
        package.update(raw)
        if mode != "Standard" or difficulty not in targets:
            continue
        meta = standard_difficulty(info, difficulty)
        speed = meta.get("noteJumpMovementSpeed", meta.get("_noteJumpMovementSpeed"))
        if type(speed) not in (int, float) or not np.isfinite(speed) or speed <= 0:
            raise ValueError(f"Missing or invalid NJS for {folder.name}/{difficulty}")
        # An unreferenced njsEventData table alone does not change gameplay.
        if b'"njsEvents"' in raw or b'"_njsEvents"' in raw:
            chart = json.loads(raw)
            if chart.get("njsEvents") or chart.get("_njsEvents"):
                raise ValueError(f"Variable NJS events in {folder.name}/{difficulty}")
        if b'"noteJumpMovementSpeed"' in raw or b'"_noteJumpMovementSpeed"' in raw:
            raise ValueError(f"Check per-object NJS in {folder.name}/{difficulty}")
        found[difficulty] = speed
    if package.hexdigest() != folder.name:
        raise ValueError(f"Package hash mismatch for {folder.name}")
    if found.keys() != targets:
        raise ValueError(f"Missing Standard difficulty in {folder.name}")
    return found


def ordered_njs(raw_dir, maps, boards, families):
    """Align features by leaderboard ID, never by filesystem or catalogue order."""
    if len(set(boards)) != len(boards):
        raise ValueError("Duplicate leaderboard")
    expected = dict(zip(boards, families, strict=True))
    by_board = {}
    for h, group in maps.items():
        selected = {b: d for b, d in group.items() if b in expected}
        if not selected:
            continue
        if any(expected[b] != h or b in by_board for b in selected):
            raise ValueError("Board and frozen package disagree")
        speed = package_njs(raw_dir / h, set(selected.values()))
        by_board.update({b: speed[d] for b, d in selected.items()})
    if by_board.keys() != expected.keys():
        raise ValueError("Missing leaderboard in snapshot")
    return np.array([by_board[b] for b in boards], dtype=np.float64)


def build(dump, out=OUT, pairs=300_000):
    if pairs <= 0:
        raise ValueError("Expected a positive number of training pairs")
    if out.exists():
        raise FileExistsError(f"Refusing to replace {out}")
    for name, wanted in PINNED.items():
        if digest(PILOT / name) != wanted:
            raise ValueError(f"Frozen pilot file changed: {name}")
    train = load_pairs(PILOT, "train")
    # Only metadata from validation. Do not load its score or index arrays.
    with np.load(PILOT / "val.npz", allow_pickle=False) as z:
        val_boards, val_families = z["boards"].tolist(), z["families"]
    if set(train.families) & set(val_families):
        raise ValueError("Overlapping train and validation packages")
    n_train = len(train.boards)
    boards = train.boards + val_boards
    # catalog() checks the pinned dump SHA-256 and reads only the map metadata.
    njs = ordered_njs(ROOT, catalog(dump), boards, np.r_[train.families, val_families])
    mu, std = float(njs[:n_train].mean()), float(njs[:n_train].std(ddof=0))
    if not std > 0:
        raise ValueError("Constant training NJS")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        shutil.copyfile(PILOT / "worker/charts.npz", work / "charts.npz")
        if digest(work / "charts.npz") != PINNED["worker/charts.npz"]:
            raise ValueError("Chart copy mismatch")
        np.save(work / "njs.npy", ((njs - mu) / std).astype(np.float32))
        for seed in SEEDS:
            i, j, y = train.sample(np.random.default_rng(seed), pairs)
            np.savez(
                work / f"draws_{seed}.npz", i=i, j=j, y=y, seed=seed, n_train=n_train
            )
        manifest = dict(
            files={p.name: digest(p) for p in sorted(work.iterdir())},
            pairs=pairs,
            seeds=list(SEEDS),
            n_train=n_train,
            n_val=len(val_boards),
            njs_mean=mu,
            njs_std=std,
            njs_event_charts=0,
            train_sha256=PINNED["train.npz"],
            val_sha256=PINNED["val.npz"],
            snapshot_sha256=SHA256,
        )
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        work.rename(out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--pairs", type=int, default=300_000)
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
