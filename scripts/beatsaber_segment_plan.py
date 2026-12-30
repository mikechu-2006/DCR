"""Build a private deterministic replay queue, exclusively from the frozen train split."""

from pathlib import Path
import hashlib
import json
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import beatsaber_pairs as b
from scripts.beatsaber_preflight import blocks, SHA256

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/beatsaber"
PILOT = BASE / "pilot"
CACHE = BASE / "50cda5356565"
RUN = ROOT / "runs/beatsaber/segment20/batch1"
PLAN = RUN / "plan.npz"
SEED = 20261229


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(sid, uid):
    return hashlib.sha256(f"{sid}/{uid}".encode()).hexdigest()


def recover(dump, train):
    if digest(dump) != SHA256:
        raise ValueError("Unexpected original snapshot")
    with zipfile.ZipFile(dump) as z, z.open(z.infolist()[0]) as stream:
        it = blocks(stream)
        boards = {
            m["Id"]: m["Hash"].lower() for m in next(it) if m["ModeName"] == "Standard"
        }
        ix = {k: i for i, k in enumerate(boards)}
        families = dict(zip(train.boards, train.families, strict=True))
        accounts = {}
        parts = []
        for batch in it:
            rows = []
            for s in batch:
                bid = s["LeaderboardId"]
                if bid not in ix or s.get("Modifiers") != "":
                    continue
                acc, t, uid = s.get("Accuracy"), s.get("Timepost"), s.get("PlayerId")
                if not (acc and 0 < acc <= 1 and t and t > 0 and uid):
                    continue
                user = accounts.setdefault(uid, len(accounts))
                if bid in families:
                    rows.append(
                        (user, int(t) // (180 * 86400), ix[bid], acc, int(s["Id"]), t)
                    )
            if rows:
                parts.append(
                    np.array(rows, dtype=b._DTYPE + [("sid", "i8"), ("time", "i8")])
                )
    users, side, _ = b._partitions(len(accounts), boards, families)
    x = np.concatenate(parts)
    x = x[users[x["user"]] == 0]
    np.testing.assert_equal(side[x["board"]], 0)
    x.sort(order=["user", "period", "board", "acc"])

    def diff(x):
        return (np.diff(x["user"]) != 0) | (np.diff(x["period"]) != 0)

    x = x[np.r_[diff(x) | (np.diff(x["board"]) != 0), True]]
    n = np.diff(np.r_[0, np.flatnonzero(diff(x)) + 1, len(x)])
    x = x[np.repeat(n > 1, n)]
    np.testing.assert_array_equal(np.diff(train.offsets), n[n > 1])
    np.testing.assert_array_equal(train.acc, x["acc"])
    np.testing.assert_array_equal(
        np.array(list(boards))[x["board"]], np.array(train.boards)[train.index]
    )
    return x, list(accounts)


def chart(bid):
    with np.load(CACHE / f"{bid}.npz", allow_pickle=False) as d:
        return d["notes"], d["chain_heads"] | d["arc_ends"]


def usable(notes, masked):
    bins = (notes[:, 0] // 20).astype(int)
    return int((np.bincount(bins[~masked], minlength=bins.max() + 1)[:-1] >= 20).sum())


def schedule(train, eligible, limit):
    # Each pass samples an unused record per chart plus an unused partner
    # from the same player-period if one exists. Rotate chart order each pass.
    rng = np.random.default_rng(SEED)
    valid = eligible[train.index]
    by_chart = [[] for _ in train.boards]
    for row in rng.permutation(np.flatnonzero(valid)):
        by_chart[train.index[row]].append(row)
    used = ~valid
    order = []
    while len(order) < limit:
        before = len(order)
        for k in rng.permutation(len(by_chart)):
            pool = by_chart[k]
            while pool and used[pool[-1]]:
                pool.pop()
            if not pool:
                continue
            row = pool.pop()
            used[row] = True
            order.append(row)
            j = train.offsets.searchsorted(row, side="right") - 1
            a, c = train.offsets[j : j + 2]
            other = np.flatnonzero(~used[a:c])
            if len(other):
                pair = a + rng.choice(other)
                used[pair] = True
                order.append(pair)
            if len(order) >= limit:
                break
        if len(order) == before:
            break
    return np.asarray(order[:limit])


def main(dump):
    os.umask(0o077)
    RUN.mkdir(exist_ok=True, parents=True)
    if PLAN.exists() or (RUN / "notes.sqlite3").exists():
        raise FileExistsError("Queue already exists")
    sha = digest(PILOT / "train.npz")
    if (
        sha
        != json.loads((BASE / "njs300k" / "manifest.json").read_text())["train_sha256"]
    ):
        raise ValueError("Changed split")
    train = b.load_pairs(PILOT, "train")
    x, uids = recover(dump, train)
    counts = np.array([usable(*chart(bid)) for bid in train.boards])
    rows = schedule(train, counts > 0, 40000)
    selected = x[rows]
    if len(np.unique(selected["sid"])) != len(rows):
        raise ValueError("Repeated score")
    fingerprint = [
        identity(sid, uids[user])
        for sid, user in zip(selected["sid"], selected["user"])
    ]
    tmp = PLAN.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        row=rows,
        score=selected["sid"],
        time=selected["time"],
        fingerprint=fingerprint,
        sha=sha,
        windows=counts,
    )
    tmp.replace(PLAN)
    print(
        dict(
            train=len(x),
            eligible_charts=int((counts > 0).sum()),
            queue=len(rows),
            charts=len(set(train.index[rows])),
            windows=int(counts.sum()),
            sha=digest(PLAN),
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
