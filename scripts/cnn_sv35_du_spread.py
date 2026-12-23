"""Score spread at fixed endpoints, independent of any probability calibration."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_du_summary as du


def spread(d):
    q1, q99 = np.quantile(d, [.01, .99])
    return dict(charts=len(d), minimum=float(d.min()), maximum=float(d.max()), span=float(np.ptp(d)),
                std=float(d.std()), central98=float(q99-q1))


def main():
    out = du.ROOT / "readout"
    cv = du.CalibrationCV()
    result = {}
    for arm in ("HA30", *du.ARMS):
        data = result[arm] = {}
        for s in du.ext.SEEDS:
            if arm == "HA30":
                folder = du.ROOT / "HA" / str(s) / "joint"
            elif arm == "HA":
                folder = du.ROOT / "extension/50" / str(s)
            else:
                folder = out / arm / str(s)
            if not (folder / "result.json").exists():
                continue
            info = du.ext.read(folder / "result.json")
            for part in (("val",) if arm == "HA30" else ("train", "val")):
                f = folder / f"{part}_scores.csv"
                if du.ext.sha(f) != info["files"][f.name]:
                    raise ValueError("Changed chart predictions")
                table = pd.read_csv(f, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
                d = table.score.to_numpy()
                row = data.setdefault(part, {})[s] = spread(d)
                if "u" in table:
                    row["abs_u_max"] = float(table.u.abs().max())
                if part == "val":
                    d = cv.read_scores(f)
                    gaps = np.abs(d[cv.val.ib]-d[cv.val.ia])
                    row.update(max_gap=float(gaps.max()), gap99=float(np.quantile(gaps, .99)))
        for part, rows in data.items():
            print(arm, part, len(rows), {k: round(float(np.mean([r[k] for r in rows.values()])), 5)
                                         for k in rows[0]})
    (out / "spread.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
