"""Export the Full P4 s1 deployment heads and verify against the published scores."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEADS = ROOT / "data/reform/mma_h4c"
PUBLISHED = ROOT / "results/unified/full_p4_s1/scores_ext.parquet"
CHECKPOINT = ROOT / "runs/d2v_e1_e3/h4c/a20d/train/D/s1/last.pt"
CHECKPOINT_SHA = "78218131df0a2d603945b0c52a4d8d521d7222658ec2931e7b44d25155c0e65b"
EXT5_CHECKPOINT_SHA = "a21245dacacf9c6b546e808f8a38a730c16bb8c274d256e845b01f14edd5711c"
D_FEATURES = ["D", "msd", "sunny", "log_n", "od", "log_len"]
CM_FEATURES = ["msd_overall", "sunny_star"]


def assert_parity(name, actual, expected, tolerance=1e-5):
    import numpy as np

    error = float(np.max(np.abs(actual - expected)))
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f"{name}: maximum score error {error} exceeds {tolerance}")
    print(f"{name}: maximum error vs published scores {error:.3g}", flush=True)


def checkpoint_parameters(checkpoint, sha):
    if sha == EXT5_CHECKPOINT_SHA:
        import torch

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("external_calibration_base_sha256") != CHECKPOINT_SHA:
            raise ValueError("The ext5 checkpoint has a different base model")
        calibration = state["external_calibration"]
    else:
        if sha != CHECKPOINT_SHA:
            raise ValueError("Unexpected Full P4 s1 checkpoint")
        source = ROOT / "results/unified/full_p4_s1/last_pt_external_calibration.json"
        payload = json.loads(source.read_text())
        calibration = {"variant": "ext5", **payload["variants"]["ext5"]}
    if calibration["variant"] != "ext5" or calibration["features"] != D_FEATURES:
        raise ValueError("Checkpoint calibration does not match the D_ext5 feature contract")
    return {"w": calibration["weights"], "mu": calibration["mu"], "sd": calibration["sd"],
            "features": D_FEATURES}


def export_heads(output=HEADS, checkpoint=CHECKPOINT):
    import hashlib
    import numpy as np
    import pandas as pd

    from scripts.add_external_arms import load_ext
    from scripts.make_full_p4_scores import _load_content, parse_args

    with checkpoint.open("rb") as source:
        sha = hashlib.file_digest(source, "sha256").hexdigest()
    d_head = checkpoint_parameters(checkpoint, sha)
    args = parse_args(["--fit-pairs", "2000000"])
    split = pd.read_parquet(ROOT / args.split_table,
                            columns=["player_id", "beatmap_id", "loss", "split"])
    published = pd.read_parquet(PUBLISHED).set_index("beatmap_id", verify_integrity=True)
    ext = load_ext(published.reset_index(), ROOT / args.signal_table, ROOT / args.meta_table)
    values = np.column_stack([published.D, ext[D_FEATURES[1:]].to_numpy(np.float32)])
    valid = published.D_ext5.notna()
    z = ((values[valid] - d_head["mu"]) / d_head["sd"]).astype(np.float32)
    assert_parity("D_ext5", z @ np.asarray(d_head["w"], dtype=np.float32), published.D_ext5[valid])
    output.mkdir(parents=True, exist_ok=True)
    (output / "D_ext5.json").write_text(json.dumps(d_head) + "\n")

    ids, content, _, _ = _load_content(ROOT / args.cm3p_table)
    expected_cm = published.cm3p_ext.dropna()
    content = content[pd.Index(ids).get_indexer(expected_cm.index)]
    signals = pd.read_parquet(ROOT / args.signal_table, columns=["beatmap_id", *CM_FEATURES])
    extras = signals.set_index("beatmap_id").loc[expected_cm.index].to_numpy()
    train = expected_cm.index.isin(split.loc[split.split == "train", "beatmap_id"])
    cm_mu = content[train].mean(axis=0)
    cm_sd = content[train].std(axis=0) + 1e-8
    ex_mu = extras[train].mean(axis=0)
    ex_sd = extras[train].std(axis=0) + 1e-8
    z_cm = np.column_stack([(content - cm_mu) / cm_sd, (extras - ex_mu) / ex_sd])
    # Recover the frozen train-only head from its published predictions on train.
    cm_w, _, rank, _ = np.linalg.lstsq(z_cm[train], expected_cm[train], rcond=None)
    if rank != z_cm.shape[1]:
        raise ValueError("Published cm3p_ext head cannot be recovered")
    assert_parity("cm3p_ext", z_cm @ cm_w, expected_cm)
    (output / "cm3p_ext.json").write_text(json.dumps({
        "w": cm_w.tolist(), "mu": [*cm_mu.tolist(), *ex_mu.tolist()],
        "sd": [*cm_sd.tolist(), *ex_sd.tolist()], "features": CM_FEATURES,
    }) + "\n")


if __name__ == "__main__":
    export_heads()
