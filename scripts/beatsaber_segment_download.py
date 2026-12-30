"""Collect only BSOR note ranges. Store ordinary base scores in chart order."""

import collections
import concurrent.futures as futures
import datetime
import email.utils
import fcntl
import json
import os
import re
import sqlite3
import struct
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import requests
import urllib3

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.beatsaber_segment_plan import (
    PLAN,
    RUN,
    PILOT,
    chart,
    usable,
    identity,
    digest,
    b,
)

DB = RUN / "notes.sqlite3"
TARGET = 20000
HOSTS = {"cdn.replays.beatleader.com", "api.beatleader.com"}
LOCAL = threading.local()
LOCK = threading.Lock()
next_request = 0.0


class Skip(Exception):
    pass


class Retry(Exception):
    pass


def pace(delay=0):
    global next_request
    with LOCK:
        now = time.monotonic()
        if delay:
            next_request = max(next_request, now + delay)
        else:
            time.sleep(max(0, next_request - now))
            next_request = time.monotonic() + 0.5


def retry_delay(value):
    try:
        return max(60, int(value))
    except (ValueError, TypeError):
        try:
            return max(
                60, email.utils.parsedate_to_datetime(value).timestamp() - time.time()
            )
        except (ValueError, TypeError, OverflowError):
            return 120


def request(link, span=None):
    host = urlsplit(link)
    if host.scheme != "https" or host.netloc not in HOSTS:
        raise Skip("host")
    if not hasattr(LOCAL, "client"):
        LOCAL.client = requests.Session()
        # Keep both metadata and replay traffic off the local proxy, including retries.
        LOCAL.client.trust_env = False
        LOCAL.client.headers.update(
            {
                "User-Agent": "DCR-BeatSaberResearch/0.1 (note ranges only)",
                "Accept-Encoding": "identity",
            }
        )
    headers = {}
    if span:
        start, end = span
        headers["Range"] = f"bytes={start}-{end}"
    phase = "notes" if span else "meta"
    pace()
    with LOCAL.client.get(
        link, stream=True, allow_redirects=False, headers=headers, timeout=(10, 25)
    ) as res:
        if res.status_code == 429:
            delay = retry_delay(res.headers.get("Retry-After"))
            pace(delay)
            print("rate limited, backing off", delay, flush=True)
            raise Retry("rate_limit")
        if res.status_code >= 500 or res.status_code == 408:
            raise Retry(f"{phase}_{res.status_code}")
        if res.status_code != (206 if span else 200):
            raise Skip(f"{phase}_{res.status_code}")
        if not span:
            data = bytearray()
            for chunk in res.iter_content(16384):
                data += chunk
                if len(data) > 262144:
                    raise Skip("oversize_meta")
            return json.loads(data)
        cr = res.headers.get("Content-Range", "")
        if (
            not re.fullmatch(f"bytes {start}-{end}/[0-9]+", cr)
            or res.headers.get("Content-Encoding", "identity") != "identity"
        ):
            raise Skip("invalid_range")
        n = end - start + 1
        raw = res.raw.read(n + 1)
        if len(raw) != n:
            raise Retry("incomplete")
        return raw


def decode(raw, meta, notes, special):
    (n,) = struct.unpack_from("<i", raw)
    if not 0 < n <= (len(raw) - 5) // 16:
        raise Skip("note_count")
    pos = 4
    rows = []
    counts = [0] * 4
    for _ in range(n):
        nid, _, ts, kind = struct.unpack_from("<iffi", raw, pos)
        pos += 16
        if not 0 <= kind <= 3:
            raise Skip("event_type")
        counts[kind] += 1
        dist = before = after = 0.0
        if kind < 2:
            dist, _, before, after = struct.unpack_from("<4f", raw, pos + 56)
            pos += 72
        if kind != 3 and nid // 10000 != 7:
            rows.append((nid, ts, kind, dist, before, after))
    if pos + 1 != len(raw) or raw[pos] != 3:
        raise Skip("layout")
    if counts[1:] != [meta[k] for k in ("badCuts", "missedNotes", "bombCuts")]:
        raise Skip("counters")
    if len(rows) != len(notes):
        raise Skip("chart_count")
    events = np.array(rows)
    if not np.isfinite(events).all():
        raise Skip("nonfinite")
    ids = events[:, 0] % 10000
    ix = np.lexsort((events[:, 1], ids))
    t, x, y, c, d = notes.T
    mirror = (
        (3 - x) * 1000
        + y * 100
        + (1 - c) * 10
        + np.array([0, 1, 3, 2, 5, 4, 7, 6, 8])[d.astype(int)]
    )
    for flipped, key in enumerate((notes[:, 1:] @ [1000, 100, 10, 1], mirror)):
        order = np.lexsort((t, key))
        if (
            np.array_equal(key[order], ids[ix])
            and np.max(abs(t[order] - events[ix, 1])) <= 0.001
        ):
            break
    else:
        raise Skip("alignment")
    # Restore chart order after matching simultaneous cuts by position and hand.
    aligned = np.empty_like(events)
    aligned[order] = events[ix]
    scoring = aligned[:, 0] // 10000
    if not np.isin(scoring[~special], [0, 3]).all():
        raise Skip("unexpected_special")

    def points(q, cap):
        return np.floor(0.5 + cap * np.clip(q, 0, 1))

    scores = (
        points(aligned[:, 4], 70)
        + points(aligned[:, 5], 30)
        + points(1 - aligned[:, 3] / 0.3, 15)
    )
    scores[aligned[:, 2] != 0] = 0
    scores[special] = 255
    return scores.astype("u1").tobytes(), flipped


def fetch(job):
    sid, board, stamp, fingerprint, acc = job
    meta = request(f"https://api.beatleader.com/score/{sid}")
    if (
        meta["id"] != sid
        or meta["leaderboardId"] != board
        or meta["timepost"] != stamp
        or meta.get("modifiers") != ""
    ):
        raise Skip("metadata")
    if identity(sid, meta["playerId"]) != fingerprint:
        raise Skip("player")
    if not abs(meta["accuracy"] - acc) < 1e-6:
        raise Skip("accuracy")
    offsets = meta.get("offsets")
    if not offsets or not meta.get("replay"):
        raise Skip("missing")
    a, c = offsets["notes"], offsets["walls"]
    if not (
        isinstance(a, int) and isinstance(c, int) and 0 < a < c and c - a <= 4000000
    ):
        raise Skip("offsets")
    raw = request(meta["replay"], (a, c - 1))
    notes, special = chart(board)
    scores, flip = decode(raw, meta, notes, special)
    return ("ok", scores, flip, len(raw), usable(notes, special))


def attempt(job):
    for k in range(4):
        try:
            return fetch(job)
        except Skip as e:
            return (str(e), None, 0, 0, 0)
        except (ValueError, KeyError, TypeError, struct.error, IndexError):
            return ("format", None, 0, 0, 0)
        except (requests.RequestException, urllib3.exceptions.HTTPError, Retry) as e:
            reason = str(e) if isinstance(e, Retry) else "transport"
            if k < 3:
                time.sleep(3 * 2**k)
    return ("retry_" + reason, None, 0, 0, 0)


def status(db, state):
    counts = dict(db.execute("select status,count(*) from results group by status"))
    charts, windows, volume, notes, mirrors = db.execute(
        "select count(distinct board),sum(windows),sum(bytes),sum(length(scores)),sum(flip) from results where status='ok'"
    ).fetchone()
    groups = db.execute(
        "select count(*) from (select period from results where status='ok' group by period having count(*)>=2)"
    ).fetchone()[0]
    out = dict(
        time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        state=state,
        connection="direct",
        target=TARGET,
        processed=sum(counts.values()),
        accepted=counts.get("ok", 0),
        charts=charts,
        player_periods_with_pairs=groups,
        windows=windows or 0,
        note_slots=notes or 0,
        accepted_range_bytes=volume or 0,
        mirrors=mirrors or 0,
        counts=counts,
    )
    tmp = RUN / "status.tmp"
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(RUN / "status.json")
    print(json.dumps(out), flush=True)
    return out["accepted"]


def main():
    os.umask(0o077)
    with (RUN / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with np.load(PLAN, allow_pickle=False) as z:
            plan = dict(z)
        if str(plan["sha"]) != digest(PILOT / "train.npz"):
            raise ValueError("Changed train split")
        train = b.load_pairs(PILOT, "train")
        db = sqlite3.connect(DB)
        db.execute("pragma journal_mode=wal")
        db.execute("create table if not exists source (sha text primary key)")
        db.execute(
            "create table if not exists results (seq integer primary key, train_row integer unique, board integer, period integer, status text, scores blob, flip integer, bytes integer, windows integer)"
        )
        sha = digest(PLAN)
        with db:
            db.execute(
                "insert or ignore into source select ? where not exists (select 1 from source)",
                (sha,),
            )
        if db.execute("select sha from source").fetchone() != (sha,):
            raise ValueError("Wrong queue")

        def job(i):
            row = plan["row"][i]
            return (
                int(plan["score"][i]),
                train.boards[train.index[row]],
                int(plan["time"][i]),
                str(plan["fingerprint"][i]),
                float(train.acc[row]),
            )

        finished = {
            i
            for i, in db.execute(
                "select seq from results where status not like 'retry_%'"
            )
        }
        pending = iter(i for i in range(len(plan["row"])) if i not in finished)
        count = status(db, "running")
        last = time.monotonic()
        failed = 0
        with futures.ThreadPoolExecutor(max_workers=4) as pool:
            running = collections.deque()
            while count < TARGET:
                while len(running) < min(4, TARGET - count):
                    i = next(pending, None)
                    if i is None:
                        break
                    running.append((i, pool.submit(attempt, job(i))))
                if not running:
                    break
                i, f = running.popleft()
                res = f.result()
                row = int(plan["row"][i])
                period = int(train.offsets.searchsorted(row, side="right") - 1)
                with db:
                    db.execute(
                        "insert or replace into results values (?,?,?,?,?,?,?,?,?)",
                        (i, row, int(train.index[row]), period, *res),
                    )
                count += int(res[0] == "ok")
                failed = failed + 1 if res[0].startswith("retry_") else 0
                if i < 5 or time.monotonic() - last > 25 or failed >= 4:
                    status(db, "running")
                    last = time.monotonic()
                if failed >= 4:
                    status(db, "backoff")
                    time.sleep(300)
                    failed = 0
                if (RUN / "pause").exists():
                    status(db, "paused")
                    return
        status(db, "complete" if count == TARGET else "queue_exhausted")


if __name__ == "__main__":
    main()
