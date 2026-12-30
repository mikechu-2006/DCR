import struct
from types import SimpleNamespace
import numpy as np
import pytest

from scripts import beatsaber_segment_download as downloader
from scripts.beatsaber_segment_plan import schedule


def event(nid, ts, kind=0):
    record = struct.pack("<iffi", nid, ts - 0.02, ts, kind)
    if kind in (0, 1):
        record += struct.pack("<56x4f", 0.0, 0.0, 1.0, 1.0)
    return record


def raw(*rows):
    return struct.pack("<i", len(rows)) + b"".join(rows) + b"\x03"


def test_mirrored_out_of_order_with_chain():
    # [time, column, row, color, direction], horizontal mirror swaps hand.
    notes = np.array([[1, 0, 1, 1, 2], [1, 3, 0, 0, 4], [2, 1, 2, 1, 8]], float)
    events = raw(
        event(30015, 1, 2),
        event(33103, 1),
        event(62208, 2),
        event(72208, 2.1),
        event(30000, 3, 3),
    )
    meta = dict(badCuts=0, missedNotes=1, bombCuts=1)
    scores, mirror = downloader.decode(
        events, meta, notes, np.array([False, False, True])
    )
    assert mirror == 1 and list(scores) == [115, 0, 255]
    with pytest.raises(downloader.Skip, match="counters"):
        downloader.decode(events, dict(meta, missedNotes=2), notes, np.zeros(3, bool))


def test_alignment_and_miss():
    notes = np.array([[1, 0, 0, 0, 0], [2, 3, 1, 1, 3]], float)
    data = raw(event(30000, 1, 1), event(33113, 2))
    meta = dict(badCuts=1, missedNotes=0, bombCuts=0)
    scores, flip = downloader.decode(data, meta, notes, np.zeros(2, bool))
    assert not flip and list(scores) == [0, 115]
    notes[0, 0] += 0.01
    with pytest.raises(downloader.Skip, match="alignment"):
        downloader.decode(data, meta, notes, np.zeros(2, bool))


def test_queue_pairs_and_no_duplicates():
    train = SimpleNamespace(
        boards=["a", "b", "c"],
        index=np.array([0, 1, 0, 1, 2]),
        offsets=np.array([0, 2, 5]),
    )
    rows = schedule(train, np.array([True, True, False]), 100)
    assert sorted(rows) == [0, 1, 2, 3]
    assert set(rows[:2]) in ({0, 1}, {2, 3})


def test_direct_even_with_proxy_environment(monkeypatch):
    monkeypatch.setenv("https_proxy", "http://localhost:7897")
    monkeypatch.setenv("ALL_PROXY", "http://localhost:7897")
    monkeypatch.setattr(downloader, "LOCAL", SimpleNamespace())
    monkeypatch.setattr(downloader, "pace", lambda: None)
    seen = []

    def send(self, request, **kwargs):
        assert self.trust_env is False
        assert not kwargs["proxies"]
        seen.append(request.url)
        raise downloader.Retry("mock")

    monkeypatch.setattr(downloader.requests.Session, "send", send)
    for host in downloader.HOSTS:
        with pytest.raises(downloader.Retry):
            downloader.request(f"https://{host}/sample")
    assert len(seen) == 2


def test_refuse_full_replay(monkeypatch):
    class Full:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        @property
        def raw(self):
            raise AssertionError("Full replay was read")

    monkeypatch.setattr(downloader, "pace", lambda: None)
    monkeypatch.setattr(
        downloader.LOCAL,
        "client",
        SimpleNamespace(get=lambda *args, **kwargs: Full()),
        raising=False,
    )
    with pytest.raises(downloader.Skip, match="notes_200"):
        downloader.request("https://cdn.replays.beatleader.com/a.bsor", (10, 20))
