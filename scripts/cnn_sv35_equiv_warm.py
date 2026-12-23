"""Compare exactly the same first 100k draws. HC/HT warm are S checkpoints."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_equiv_summary as summary
from scripts.cnn_sv35_equiv_train import C2NoSV, EVENTS, base
from dcr.cnn_sv35_relative import RelativeNoSV


def verify_start(folder, cfg, model, cls, stats):
    """Reconstruct both stage starts, including the untied reference weights."""
    digest = base.rf.old.state_digest
    seed = cfg["seed"]
    summary.require(cfg, folder, initial=digest(model), events=EVENTS, max_frames=480000)
    for name, sha in cfg["sources"].items():
        if summary._sha(summary.p4.ROOT / name) != sha:
            raise ValueError(f"Training source mismatch {name}")
    ref_arm = "M" if cfg["arm"] == "M" else "H60"
    orig = summary.study.ROOT / str(seed) / ref_arm
    ref = json.loads((orig / "result.json").read_text())
    if cls is base.NoSV:
        summary.require(ref, orig, init_sha256=digest(model.local))
    joint = folder.parent / "joint"
    if not (joint / "result.json").exists():
        return
    nxt = json.loads((joint / "result.json").read_text())["config"]
    target = cls(ref_arm, seed, stats)
    if cls is base.NoSV and ref_arm == "H60":
        summary.require(ref, orig, attn_init_sha256=digest(target.attention))
    ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    missing, extra = target.load_state_dict(ck["model"], strict=False)
    expected = set() if ref_arm == "M" else {"attention." + k for k in target.attention.state_dict()}
    if extra or set(missing) != expected:
        raise ValueError(f"Wrong transfer from {folder}")
    summary.require(nxt, joint, initial=digest(target), sources=cfg["sources"], events=EVENTS)


def warm_scores(cv, code, seed):
    seed_id = str(seed)
    stats = json.loads((summary.study.ROOT / "stats.json").read_text())
    ref = code in ("M", "S")
    folder = (summary.study.ROOT / seed_id / code if ref else summary.ROOT / code / seed_id) / "warm"
    if not (folder / "result.json").exists():
        return None
    row = json.loads((folder / "result.json").read_text())
    cfg = row if ref else row["config"]
    arm = "M" if code[0] == "M" else "S"
    steps, views = summary.p4.manifest()["plans"][seed_id]["warm"]
    summary.require(cfg, folder, seed=seed, stage="warm", protocol=summary.p4.PROTOCOL, arm=arm,
                    steps=steps, views=views, power=2, scale=.4, od_input="head", sv=False)
    ck = folder / "final.pt"
    csv = folder / "val_scores.csv"
    hashes = ({"final.pt": row["checkpoint_sha256"], "val_scores.csv": row["val_scores_sha256"]}
              if ref else row["files"])
    if hashes["final.pt"] != summary._sha(ck) or hashes["val_scores.csv"] != summary._sha(csv):
        raise ValueError(f"Inconsistent warm artifact {folder}")
    if not ref:
        summary.require(cfg, folder, code=code, c2=code not in summary.AUGMENTED, relative=code.endswith("T"),
                        plan=summary.stage_plans(seed)["warm"])
        cls = (base.NoSV if code in summary.AUGMENTED
               else RelativeNoSV if code.endswith("T") else C2NoSV)
        model = cls(arm, seed, stats)
        verify_start(folder, cfg, model, cls, stats)
        state = torch.load(ck, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError(f"Inconsistent warm config {folder}")
        model.load_state_dict(state["model"])
        if model.local.conv1.weight[:, 12:].count_nonzero():
            raise ValueError("Inactive features changed")
    return cv.read_scores(csv)


def main():
    cv = summary.CalibrationCV()
    for seed in summary.SEEDS:
        for code in ("M", "MC", "MT", "MA", "S", "HC", "HT", "HA"):
            values = warm_scores(cv, code, seed)
            if values is None:
                continue
            scores = cv.crossfit(values, by="family", include_length=False)
            nll = np.average(scores["global_loss"], weights=cv.val.weight)
            print(f"seed={seed} warm={code} oof_nll={nll:.6f}")


if __name__ == "__main__":
    main()
