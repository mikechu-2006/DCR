"""Count non-default DT/HT rates in raw mania scores.sql before any training filters."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import sys
import tarfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_htdt_data as training

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
STANDARD = {"DT": 1.5, "HT": 0.75}


def scan(stream):
    columns = []
    counts = Counter()
    rates = Counter()
    ids = {}
    samples, users, charts = [], set(), set()
    for line in stream:
        if line.startswith(b"  `"):
            columns.append(line.split(b"`")[1].decode())
        if not line.startswith(b"INSERT INTO"):
            continue
        assert [columns[i] for i in (0, 2, 6, 12, 13, 14)] == [
            "id", "ruleset_id", "ranked", "data", "pp", "legacy_score_id"
        ]
        rows = line.split(b"VALUES (", 1)[1].rstrip(b";\r\n")
        assert rows.endswith(b")")
        for row in rows[:-1].split(b"),("):
            fields = row.split(b",", 12)
            counts["all"] += 1
            if fields[2].strip(b"'") != b"3":
                continue
            counts["mania"] += 1
            assert fields[6] in (b"0", b"1")
            counts["mania_ranked_field_zero"] += int(fields[6] == b"0")
            if b"speed_change" not in fields[12]:
                continue
            counts["has_speed_change"] += 1
            tail = fields[12].rsplit(b",", len(columns) - 13)
            data = json.loads(tail[0].strip(b"'").replace(b'\\"', b'"'))
            mods = {m["acronym"]: m.get("settings", {}) for m in data.get("mods", [])}
            for mod, default in STANDARD.items():
                rate = mods.get(mod, {}).get("speed_change", default)
                if rate == default:
                    continue
                assert isinstance(rate, (int, float))
                sid = int(fields[0])
                assert sid not in ids
                ids[sid] = (mod, rate, tail[1] == b"NULL", tail[2].isdigit())
                counts[mod] += 1
                counts["custom"] += 1
                counts["custom_pp_null"] += int(tail[1] == b"NULL")
                counts["custom_ranked_field_zero"] += int(fields[6] == b"0")
                counts["custom_with_legacy_id"] += int(tail[2].isdigit())
                counts["custom_with_CL"] += int("CL" in mods)
                rates[f"{mod} {rate}"] += 1
                users.add(fields[1].decode())
                charts.add(fields[3].decode())
                samples.append("INSERT INTO t VALUES (" + row.decode() + ");")
    assert counts["mania"] > 0
    # Allow every user and chart in the custom-rate rows to isolate the mod filter.
    with patch.object(training.step0, "iter_insert_lines", return_value=samples):
        counts["custom_accepted"] = sum(1 for _ in training.modern(None, users, charts))
    return dict(counts=counts, rates=rates), ids


def source(file):
    if file.suffix == ".sql":
        with file.open("rb") as stream:
            report, ids = scan(stream)
        name = "top1k"
    else:
        name = file.name[:10]
        with tarfile.open(file, mode="r|bz2", bufsize=1024 * 1024) as tar:
            member = next(m for m in tar if m.isfile() and m.name.endswith("/scores.sql"))
            with tar.extractfile(member) as stream:
                report, ids = scan(stream)
    print(name, report["counts"], flush=True)
    return name, report, ids


def main():
    os.umask(0o077)
    files = [next(RAW.glob("extracted/*_top_1000/scores.sql")), *sorted(RAW.glob("*_mania_random_10000.tar.bz2"))]
    assert len(files) == 5
    reports = {}
    unique = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for name, report, ids in pool.map(source, files):
            reports[name] = report
            for sid, row in ids.items():
                assert unique.setdefault(sid, row) == row
    counts = Counter()
    for mod, _, null_pp, legacy in unique.values():
        counts[mod] += 1
        counts["custom_pp_null"] += int(null_pp)
        counts["custom_with_legacy_id"] += int(legacy)
    counts["custom"] = len(unique)
    print("Unique score IDs", counts)
    output = ROOT / "runs/cnn_p4_sv35/htdt/dump_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(sources=reports, unique=counts), indent=2) + "\n")


if __name__ == "__main__":
    main()
