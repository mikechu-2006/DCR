"""Time-scale transform for .osu charts, without the MMA-service imports.

This is a copy of deploy/mma/cpu_service.at_rate (the routine the deployed CPU
encoder uses for custom rates).  It lives here because importing the service
pulls in hashlib.file_digest, which does not exist on the A6000 box (python
3.10).  scripts/check_rate_transform.py asserts the two implementations produce
byte-identical output wherever the service is importable.
"""
from __future__ import annotations

import re


def at_rate(raw: bytes, rate: float) -> tuple[bytes, str]:
    """Rewrite the chart so that ``rate`` is baked into the timeline.

    Same semantics as the deployed encoder: note onsets and LN ends are divided
    by the rate and rounded to whole milliseconds, uninherited timing-point
    offsets and beat lengths are divided, inherited SV multipliers and every
    other field are preserved, breaks / bookmarks / audio offsets are divided.
    """
    text = raw.decode("utf-8-sig")
    if not (re.search(r"^Mode:\s*3\s*$", text, re.M)
            and re.search(r"^CircleSize:\s*4(?:\.0+)?\s*$", text, re.M)):
        raise ValueError("Only osu!mania 4K charts can be calculated")
    if rate == 1:
        return raw, text
    lines = []
    section = ""

    def ms(value):
        return str(round(float(value) / rate))

    for line in text.splitlines():
        if line.startswith("[") and line.endswith("]"):
            section = line
        elif line.strip() and not line.lstrip().startswith("//"):
            if section == "[TimingPoints]":
                parts = line.split(",")
                parts[0] = format(float(parts[0]) / rate, ".15g")
                if len(parts) < 7 or parts[6].strip() == "1":
                    parts[1] = format(float(parts[1]) / rate, ".15g")
                line = ",".join(parts)
            elif section == "[HitObjects]":
                parts = line.split(",")
                parts[2] = ms(parts[2])
                if int(parts[3]) & 128:
                    end, _, sample = parts[5].partition(":")
                    parts[5] = str(max(int(parts[2]) + 1, int(ms(end)))) + ":" + sample
                line = ",".join(parts)
            elif section == "[Events]" and line.strip().startswith(("2,", "Break,")):
                parts = line.split(",")
                parts[1:3] = [ms(value) for value in parts[1:3]]
                line = ",".join(parts)
            elif section == "[General]" and line.startswith(("AudioLeadIn:", "PreviewTime:")):
                key, value = line.split(":", 1)
                line = f"{key}: {-1 if value.strip() == '-1' else ms(value)}"
            elif section == "[Editor]" and line.startswith("Bookmarks:"):
                line = "Bookmarks: " + ",".join(ms(value) for value in line.split(":", 1)[1].split(",") if value.strip())
        lines.append(line)
    rendered = "\n".join(lines) + "\n"
    return rendered.encode("utf-8"), rendered
