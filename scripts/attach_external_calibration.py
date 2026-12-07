#!/usr/bin/env python3
"""attach_external_calibration -- bake a post-hoc external calibration into a checkpoint.

The D/E1+E3 checkpoint only contains the content encoder + chart head.  The
"DCR + external" arms are a post-hoc linear stack on top of the frozen D score:

    d_total = w_D * z(D) + sum_k w_k * z(x_k)

This script stores the calibration (weights, feature order, z-score mu/sd and
the fitted metrics) INSIDE the checkpoint under

    external_calibration             # requested variant, e.g. ext5
    external_calibration_variants    # all variants for reference
    external_calibration_source      # path of the calibration JSON

and, optionally, writes a sidecar <checkpoint>.external.json and updates a
checkpoint manifest with the new sha256 (keeping base_sha256).

The model/head/sig_head tensors are verified to be bit-identical before/after.
No training, no test-set usage, no change to the base weights.

Usage:
  python scripts/attach_external_calibration.py \
    --checkpoint runs/d2v_e1_e3/h4c/a20d/train/D/s1/last.pt \
    --calibration results/unified/full_p4_s1/last_pt_external_calibration.json \
    --variant ext5 \
    --manifest runs/d2v_e1_e3/h4c/a20d/train/D/s1/checkpoint_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_digest(ck: dict) -> dict:
    out = {}
    for key in ("model", "head", "sig_head", "event_head"):
        sd = ck.get(key)
        if not isinstance(sd, dict):
            continue
        h = hashlib.sha256()
        for name in sorted(sd):
            t = sd[name]
            if torch.is_tensor(t):
                h.update(name.encode())
                x = t.detach().to("cpu").contiguous()
                if x.dtype == torch.bfloat16:
                    x = x.float()
                elif x.dtype == torch.float16:
                    x = x.float()
                h.update(x.numpy().tobytes())
        out[key] = h.hexdigest()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--variant", default="ext5")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--sidecar", type=Path, default=None,
                    help="default: <checkpoint>.external.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ckpt = args.checkpoint
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}")
    payload = json.loads(args.calibration.read_text())
    variants = payload["variants"]
    if args.variant not in variants:
        raise SystemExit(f"variant {args.variant!r} not in {sorted(variants)}")
    selected = variants[args.variant]
    base_sha = sha256_file(ckpt)
    print(f"[attach] checkpoint {ckpt} sha256={base_sha}")

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    before = state_digest(ck)
    print(f"[attach] keys: {sorted(ck.keys())}")
    print(f"[attach] tensor digests: {before}")

    external = {
        "schema_version": 1,
        "protocol": payload.get("protocol", "rank-v1.1"),
        "variant": args.variant,
        "base_score": payload.get("base_score", "D"),
        "fit_split": payload.get("fit_split"),
        "fit_charts": payload.get("fit_charts"),
        "features": selected["features"],
        "weights": selected["weights"],
        "mu": selected["mu"],
        "sd": selected["sd"],
        "metrics": selected["metrics"],
        "spearman_lw": selected.get("spearman_lw"),
        "note": ("post-hoc linear calibration on top of the frozen checkpoint score; "
                 "features must be z-scored with mu/sd before applying weights; "
                 "the encoder/head weights are unchanged"),
        "source": str(args.calibration),
    }
    ck["external_calibration"] = external
    ck["external_calibration_variants"] = variants
    ck["external_calibration_source"] = str(args.calibration)
    ck["external_calibration_base_sha256"] = base_sha

    if args.dry_run:
        print(json.dumps(external, indent=2)[:2000])
        return 0

    tmp = ckpt.with_suffix(ckpt.suffix + ".tmp")
    torch.save(ck, tmp)
    chk = torch.load(tmp, map_location="cpu", weights_only=False)
    after = state_digest(chk)
    if before != after:
        raise SystemExit(f"tensor digests changed! before={before} after={after}")
    for key in ("external_calibration", "external_calibration_variants"):
        if key not in chk:
            raise SystemExit(f"missing {key} after save")
    new_sha = sha256_file(tmp)
    os.replace(tmp, ckpt)
    print(f"[attach] base tensors unchanged; new sha256={new_sha}")

    side = args.sidecar or ckpt.with_suffix(ckpt.suffix + ".external.json")
    side.write_text(json.dumps({"variant": args.variant, "base_sha256": base_sha,
                                "sha256": new_sha, **external,
                                "variants": variants}, indent=2) + "\n")
    print(f"[attach] sidecar {side}")

    if args.manifest:
        man = json.loads(args.manifest.read_text()) if args.manifest.exists() else {}
        last = man.setdefault("last", {})
        last.setdefault("base_sha256", base_sha)
        last["sha256"] = new_sha
        last["external_calibration"] = {
            "variant": args.variant,
            "features": selected["features"],
            "fit_split": payload.get("fit_split"),
            "source": str(args.calibration),
            "sidecar": str(side),
        }
        man["external_calibration_updated"] = payload.get("updated", "2026-11-28")
        args.manifest.write_text(json.dumps(man, indent=1) + "\n")
        print(f"[attach] manifest {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
