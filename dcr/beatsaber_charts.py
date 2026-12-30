"""Beat Saber Standard, decoded JSON -> sparse 100 Hz chart and 50 Hz event mass.

Format: https://bsmg.wiki/mapping/map-format/beatmap.html and audio.html.
Snapping and slice placement follow the public BeatLeader replay viewer:
https://github.com/BeatLeader/BeatSaber-Web-Replays/blob/master/src/utils/mapPostprocessor.js
No user, result or replay data enter the representation.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

# Up, down, left, right, up-left, up-right, down-left, down-right, any.
_ANGLES = np.array([90, -90, 180, 0, 135, 45, -135, -45, 0], dtype=float)
_CUSTOM_GEOMETRY = {
    "_position",
    "coordinates",
    "_tailPosition",
    "tailCoordinates",
    "_rotation",
    "worldRotation",
    "_localRotation",
    "localRotation",
    "_scale",
    "size",
    "_animation",
    "animation",
    "_cutDirection",
    "cutDirection",
}


def standard_difficulty(info: dict, difficulty: str) -> dict:
    """Resolve a unique Standard difficulty, keeping its original metadata keys."""
    if "difficultyBeatmaps" in info:
        candidates = [
            d
            for d in info["difficultyBeatmaps"]
            if d["characteristic"] == "Standard" and d["difficulty"] == difficulty
        ]
    else:
        candidates = [
            d
            for group in info.get("_difficultyBeatmapSets", [])
            if group["_beatmapCharacteristicName"] == "Standard"
            for d in group["_difficultyBeatmaps"]
            if d["_difficulty"] == difficulty
        ]
    if len(candidates) != 1:
        raise ValueError(f"expected one Standard {difficulty}, found {len(candidates)}")
    return candidates[0]


def _check_object(obj):
    custom = obj.get("customData") or obj.get("_customData") or {}
    if (
        _CUSTOM_GEOMETRY.intersection(custom)
        or custom.get("_fake")
        or custom.get("fake")
        or custom.get("_interactable") is False
        or custom.get("uninteractable")
    ):
        raise ValueError("unsupported custom geometry or fake object")


def _clock(info, chart, version, audio):
    """Return vectorized beat -> seconds. In v4 the timing file is authoritative."""
    bpm = float(info.get("audio", {}).get("bpm", info.get("_beatsPerMinute", 0)))
    if not math.isfinite(bpm) or bpm <= 0:
        raise ValueError("invalid base BPM")
    if info.get("_songTimeOffset") or info.get("_shuffle"):
        raise ValueError("unsupported legacy song offset or shuffle")
    if version == 4:
        if not audio:
            raise ValueError("v4 requires the timing JSON referenced by Info.dat")
        freq = float(audio.get("songFrequency", audio.get("_songFrequency", 0)))
        if not math.isfinite(freq) or freq <= 0:
            raise ValueError("invalid timing sample frequency")
        regions = [
            (r.get("sb", 0), r["eb"], r.get("si", 0), r["ei"])
            for r in audio.get("bpmData", [])
        ] or [
            (
                r["_startBeat"],
                r["_endBeat"],
                r["_startSampleIndex"],
                r["_endSampleIndex"],
            )
            for r in audio.get("_regions", [])
        ]
        if not regions:
            raise ValueError("missing BPM regions")
        start, end, si, ei = np.array(sorted(regions), dtype=float).T
        if (
            not np.isfinite([start, end, si, ei]).all()
            or (end <= start).any()
            or (ei <= si).any()
            or start[0] != 0
            or si[0] != 0
            or not np.allclose(start[1:], end[:-1], rtol=0, atol=1e-6)
            or (np.abs(si[1:] - ei[:-1]) > 1).any()
        ):
            raise ValueError("invalid or discontinuous BPM regions")
        seconds = si / freq
        slope = (ei - si) / (freq * (end - start))
    else:
        if version == 2:
            # Current game versions treat legacy type 10 as lighting.
            changes = [
                (r["_time"], r["_floatValue"])
                for r in chart.get("_events", [])
                if r.get("_type") == 100
            ]
        else:
            changes = [(r.get("b", 0), r["m"]) for r in chart.get("bpmEvents", [])]
        # A change at beat 0 overrides Info.dat. Last change wins at a tie.
        scale = {0: bpm}
        scale.update(changes)
        start, bpms = np.array(sorted(scale.items()), dtype=float).T
        if not np.isfinite([start, bpms]).all() or start[0] < 0 or (bpms <= 0).any():
            raise ValueError("invalid BPM change")
        slope = 60 / bpms
        seconds = np.r_[0.0, np.cumsum(np.diff(start) * slope[:-1])]

    def convert(beats):
        beats = np.asarray(beats, dtype=float)
        if not np.isfinite(beats).all() or (beats < 0).any():
            raise ValueError("invalid beat")
        idx = np.searchsorted(start, beats, side="right") - 1
        t = seconds[idx] + (beats - start[idx]) * slope[idx]
        if not np.isfinite(t).all() or (t > 24 * 3600).any():
            raise ValueError("invalid or excessive chart time")
        return t

    return convert


def _int(x):
    if not isinstance(x, (float, int)) or int(x) != x:
        raise ValueError("non-integral chart coordinate or index")
    return int(x)


def _meta(chart, kind, index):
    data = chart[kind + "Data"]
    index = _int(index)
    if not 0 <= index < len(data):
        raise ValueError(f"invalid {kind} metadata index")
    _check_object(data[index])
    return data[index]


def _objects(chart, version):
    """Return normalized notes, bombs, walls and paths in beat coordinates."""
    notes, bombs, walls, paths = [], [], [], []
    if chart.get("rotationEvents") or chart.get("spawnRotations"):
        raise ValueError("unsupported lane rotation")
    if version == 2:
        # Legacy editors reused event slots for BPM annotations such as
        # 170100. Only 0..7 denote rotations in the lightshow schema.
        if any(
            r.get("_type") in (14, 15) and r.get("_value", 0) in range(8)
            for r in chart.get("_events", [])
        ):
            raise ValueError("unsupported lane rotation")
        for n in chart.get("_notes", []):
            _check_object(n)
            pos = (n["_time"], n["_lineIndex"], n["_lineLayer"])
            if n["_type"] == 3:
                bombs.append(pos)
            else:
                notes.append((*pos, n["_type"], n["_cutDirection"], 0))
        for w in chart.get("_obstacles", []):
            _check_object(w)
            kind = w["_type"]
            if kind == 2:
                y, h = w["_lineLayer"], w["_height"]
            elif kind in (0, 1):
                y, h = (0, 5) if kind == 0 else (2, 3)
            else:
                raise ValueError("unsupported legacy wall")
            walls.append(
                (w["_time"], w["_duration"], w["_lineIndex"], y, w["_width"], h)
            )
        for arc in chart.get("_sliders", []):
            _check_object(arc)
            paths.append(
                (
                    arc["_headTime"],
                    arc["_tailTime"],
                    arc["_colorType"],
                    arc["_headLineIndex"],
                    arc["_headLineLayer"],
                    arc["_tailLineIndex"],
                    arc["_tailLineLayer"],
                    0,
                )
            )
        return notes, bombs, walls, paths

    for kind in ("colorNotes", "bombNotes", "obstacles"):
        for obj in chart.get(kind, []):
            _check_object(obj)
            if obj.get("r", 0):
                raise ValueError("unsupported lane rotation")
            n = obj if version == 3 else _meta(chart, kind, obj.get("i", 0))
            b, x, y = obj.get("b", 0), n.get("x", 0), n.get("y", 0)
            if kind == "colorNotes":
                notes.append((b, x, y, n.get("c", 0), n.get("d", 0), n.get("a", 0)))
            elif kind == "bombNotes":
                bombs.append((b, x, y))
            else:
                walls.append((b, n.get("d", 0), x, y, n.get("w", 0), n.get("h", 0)))

    for is_chain, kind in enumerate(
        ("sliders", "burstSliders") if version == 3 else ("arcs", "chains")
    ):
        for obj in chart.get(kind, []):
            _check_object(obj)
            if obj.get("hr") or obj.get("tr"):
                raise ValueError("unsupported lane rotation")
            if version == 3:
                head = obj
                b, tx, ty = obj.get("b", 0), obj.get("tx", 0), obj.get("ty", 0)
                count = obj["sc"] if is_chain else 0
            else:
                head = _meta(chart, "colorNotes", obj.get("i" if is_chain else "hi", 0))
                b = obj.get("hb", 0)
                path = _meta(chart, kind, obj.get("ci" if is_chain else "ai", 0))
                if is_chain:
                    tx, ty, count = path.get("tx", 0), path.get("ty", 0), path["c"]
                else:
                    tail = _meta(chart, "colorNotes", obj.get("ti", 0))
                    tx, ty, count = tail.get("x", 0), tail.get("y", 0), 0
            if is_chain and not 1 <= _int(count) <= 65536:
                raise ValueError("invalid chain slice count")
            paths.append(
                (
                    b,
                    obj.get("tb", 0),
                    head.get("c", 0),
                    head.get("x", 0),
                    head.get("y", 0),
                    tx,
                    ty,
                    count,
                )
            )
    return notes, bombs, walls, paths


def _angles(notes, chains):
    """Snap same-color pairs within 40 degrees of their common undirected line."""
    beats, x, y, color, direction, offset = notes.T
    base = _ANGLES[direction.astype(int)]
    # Dot-headed chains are visually dots but require a downward cut.
    down = chains & (direction == 8)
    base[down] = -90
    out = base + offset
    out[down] = -90
    snapped = np.zeros(len(notes), dtype=bool)
    i = 0
    while i < len(notes):
        j = i + 1
        while j < len(notes) and beats[j] - beats[i] < 1e-4:
            j += 1
        if j - i >= 2:
            for saber in (0, 1):
                pair = [k for k in range(i, j) if color[k] == saber]
                if len(pair) != 2:
                    continue
                a, b = pair
                ds = {direction[a], direction[b]} - {8}
                if len(ds) != 1 or (x[a] == x[b] and y[a] == y[b]):
                    continue
                line = math.degrees(math.atan2(y[b] - y[a], x[b] - x[a]))
                d = _ANGLES[int(ds.pop())]
                delta = (line - d + 90) % 180 - 90
                if abs(delta) <= 40:
                    out[pair] = d + delta
                    snapped[pair] = True
        i = j
    return out, snapped


def _walls(walls, clock):
    """Binary occupancy in the 12 visible cells on half-open time intervals."""
    pieces = defaultdict(list)
    if walls:
        first, duration = np.array(walls, dtype=float).T[:2]
        if (duration < 0).any():
            raise ValueError("negative wall duration")
        edges = np.ceil(clock([first, first + duration]) * 100 - 1e-8).astype(int).T
        for (_, _, x, y, w, h), (start, stop) in zip(walls, edges):
            x, y, w, h = map(_int, (x, y, w, h))
            # An off-grid decoration cannot occupy any input cell, even
            # when a negative dimension extends back towards the grid.
            if (
                max(x, x + w) <= 0
                or min(x, x + w) >= 4
                or max(y, y + h) <= 0
                or min(y, y + h) >= 3
            ):
                continue
            if w < 0 or h < 0:
                raise ValueError("negative wall size")
            if stop > start:
                for row in range(max(0, y), min(3, y + h)):
                    for col in range(max(0, x), min(4, x + w)):
                        pieces[108 + 4 * row + col].append((start, stop))
    for ch, spans in pieces.items():
        last = 0
        for first, end in sorted(spans):
            if end > last:
                yield np.arange(max(first, last), end) * 128 + ch
                last = end


def _pack(times, channels, values, wall_keys):
    """Linear interpolation of impulses, coalesced so dense scatter needs no add."""
    q = np.round(times * 100, 9)
    lo = q.astype(np.int64)
    frac = q - lo
    key = lo * 128 + channels
    keys = np.concatenate([key, key + 128, *wall_keys])
    vals = np.concatenate(
        [values * (1 - frac), values * frac, np.ones(sum(map(len, wall_keys)))]
    )
    valid = np.abs(vals) > 1e-10
    ids, inverse = np.unique(keys[valid], return_inverse=True)
    summed = np.bincount(inverse, weights=vals[valid])
    keep = np.abs(summed) > 1e-9
    return (
        (ids[keep] // 128).astype(np.int32),
        (ids[keep] % 128).astype(np.uint8),
        summed[keep].astype(np.float32),
    )


def parse_chart(
    info: dict, chart: dict, difficulty: str, audio: dict | None = None
) -> dict:
    """Parse one exact Standard chart. audio is timing metadata JSON only.

    Channels 0..95 use 4*(12*saber + 4*y + x) + (count,dot,cos,sin).
    Bomb and wall channels use 96+cell and 108+cell. The last eight use
    120+4*saber + (arc head,arc tail,chain head,chain slice). The sparse
    arrays have unique (frame,channel) pairs. Each sorted color note yields
    one entry in events, even on shared frames. Unattached path endpoints
    have no scoring block and contribute only to the context channels.
    """
    diff = standard_difficulty(info, difficulty)
    custom = diff.get("customData") or diff.get("_customData") or {}
    for mod in custom.get("_requirements", []) or custom.get("requirements", []) or []:
        if mod.replace(" ", "").lower() in {"noodleextensions", "mappingextensions"}:
            raise ValueError(f"unsupported requirement {mod}")
    tag = chart.get("version", chart.get("_version"))
    if tag is None and "_notes" in chart and "colorNotes" not in chart:
        # Some early v2 editors omitted the version, retaining the
        # characteristic underscored fields on every gameplay object.
        tag = "2"
    version = int(str(tag).split(".")[0])
    if version not in (2, 3, 4):
        raise ValueError("unsupported chart version")
    clock = _clock(info, chart, version, audio)
    raw, bombs, walls, paths = _objects(chart, version)
    if not raw:
        raise ValueError("empty Standard chart")
    notes = np.array(sorted(raw), dtype=float)
    if not np.isfinite(notes).all():
        raise ValueError("non-finite note")
    attrs = notes[:, 1:5]
    if (
        (attrs != np.floor(attrs)).any()
        or (attrs < 0).any()
        or (attrs >= (4, 3, 2, 9)).any()
    ):
        raise ValueError("unsupported note coordinates, color or direction")
    x, y, c, d = attrs.astype(np.int64).T
    t = clock(notes[:, 0])
    extra = []
    for beat, bx, by in bombs:
        if not (0 <= _int(bx) < 4 and 0 <= _int(by) < 3):
            raise ValueError("unsupported bomb coordinates")
        extra.append((beat, 96 + 4 * by + bx))
    chain_heads = np.zeros(len(t), dtype=bool)
    arc_ends = np.zeros(len(t), dtype=bool)
    unattached = 0
    for b, tb, color, hx, hy, tx, ty, sc in paths:
        if _int(color) not in (0, 1) or tb < b:
            raise ValueError("invalid path")
        ch = 120 + 4 * color
        for bt, px, py, tail in [(b, hx, hy, False), (tb, tx, ty, True)]:
            if not (0 <= _int(px) < 4 and 0 <= _int(py) < 3):
                raise ValueError("unsupported path coordinates")
            if sc and tail:
                continue
            extra.append((bt, ch + (2 if sc else int(tail))))
            mask = chain_heads if sc else arc_ends
            lo, hi = np.searchsorted(notes[:, 0], [bt - 1e-4, bt + 1e-4])
            matched = False
            for i in range(lo, hi):
                if x[i] == px and y[i] == py and c[i] == color:
                    mask[i] = True
                    matched = True
            unattached += int(sc > 0 and not matched)
        if sc > 1:
            extra.extend((bt, ch + 3) for bt in np.linspace(b, tb, int(sc))[1:])

    angles, snapped = _angles(notes, chain_heads)
    any_cut = (d == 8) & ~chain_heads
    radians = np.deg2rad(angles)
    cos = np.where(any_cut, 0, np.cos(radians))
    sin = np.where(any_cut, 0, np.sin(radians))
    base = 4 * (c * 12 + y * 4 + x)
    values = np.column_stack([np.ones(len(t)), d == 8, cos, sin]).ravel()
    times = np.repeat(t, 4)
    channels = (base[:, None] + np.arange(4)).ravel()
    if extra:
        beats, chs = np.asarray(extra).T
        times = np.r_[times, clock(beats)]
        channels = np.r_[channels, chs.astype(int)]
        values = np.r_[values, np.ones(len(extra))]
    frame, channel, value = _pack(times, channels, values, list(_walls(walls, clock)))
    nearest = np.floor(t * 100 + 0.5 + 1e-9).astype(np.int32)
    events = nearest // 2
    _, idx, counts = np.unique(
        nearest * 128 + base, return_inverse=True, return_counts=True
    )
    # Diagnostics use the nearest 100 Hz cell before interpolation.
    norm = np.hypot(np.bincount(idx, weights=cos), np.bincount(idx, weights=sin))
    cancellations = np.count_nonzero(norm + 1e-8 < np.bincount(idx, weights=~any_cut))
    return dict(
        frame=frame,
        channel=channel,
        value=value,
        events=events,
        length=(int(frame[-1]) // 2 + 1) * 2,
        notes=np.column_stack((t, attrs)),
        offsets=notes[:, 5],
        effective_angles=angles,
        snapped=snapped,
        chain_heads=chain_heads,
        arc_ends=arc_ends,
        unattached_chains=unattached,
        collisions=int((counts - 1).sum()),
        cancellations=int(cancellations),
    )
