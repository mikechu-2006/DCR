"""Score P4 test charts with the Columnist joint difficulty model."""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--osu-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch
    model_dir = Path(args.model_dir).resolve()
    sys.path.insert(0, str(model_dir))
    import joint_infer
    from osu_to_arrays import osu_to_arrays

    ckpt = model_dir / "joint_plain.final.pt"
    cal = json.loads((model_dir / "calibration_joint_plain.json").read_text())
    model = joint_infer.load(str(ckpt), device=args.device)
    ids = [int(x) for x in Path(args.ids).read_text().split()]
    if args.limit:
        ids = ids[:args.limit]

    rows, missing = [], []
    t0 = time.time()
    for k, bid in enumerate(ids):
        path = Path(args.osu_dir) / (str(bid) + ".osu")
        arrays = osu_to_arrays(path) if path.exists() else None
        if arrays is None:
            missing.append(bid)
            continue
        out = model.predict(*arrays)
        diff = float(out["difficulty"])
        linear = cal["linear"]
        stars = float(linear["intercept"] + linear["slope"] * diff)
        rows.append((bid, diff, stars, len(out["row_score"])))
        if (k + 1) % 100 == 0:
            print(f"scored {k + 1}/{len(ids)} elapsed {time.time() - t0:.1f}s", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write("beatmap_id,difficulty,stars_linear,rows\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:.12g},{r[2]:.12g},{r[3]}\n")

    device_name = None
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
    meta = {
        "created": datetime.now(timezone.utc).isoformat(),
        "host": os.uname().nodename,
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "device": device_name,
        "checkpoint": str(ckpt),
        "checkpoint_sha256": digest(ckpt),
        "script_sha256": digest(__file__),
        "ids_sha256": digest(args.ids),
        "ids": len(ids),
        "scored": len(rows),
        "missing": missing,
        "elapsed_s": time.time() - t0,
    }
    Path(args.meta).write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", out_path, "scored", len(rows), "missing", len(missing), "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
