"""Default A995/SV35 training-period selection. Validation and test stay on cnn_p4."""

import json
from dcr import cnn_p4 as p4

INFO = p4.ROOT / "manifests" / (p4.PROTOCOL + "_period_c.json")


def manifest():
    meta = json.loads(INFO.read_text())
    if (
        meta["protocol"] != p4.PROTOCOL
        or meta["manifest"] != p4.history._sha256(p4.SPLIT_INFO)
        or meta["rule"] != "C"
        or meta["base"] != 5
        or meta["threshold"] != 120
        or meta["hard_ge6"]
    ):
        raise ValueError("Expected A995/SV35 period C")
    return meta


def load_records(part):
    if part in ("val", "test"):
        return p4.load_records(part)
    if part != "train":
        raise ValueError("Choose one of train, val, test")
    from scripts import cnn_sv35_period_plan as plan

    info = manifest()
    raw = p4.load_records("train")
    ordered = raw.sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    scores, hashes = plan.reference()
    if hashes != info["ha50"]:
        raise ValueError("Unexpected HA50 scores")
    ordered["score"] = ordered.beatmap_id.map(scores)
    seg, _, _, drop = plan.masks(ordered)
    rejected = ordered.player_id[drop["C"][seg]]
    kept = raw[~raw.player_id.isin(rejected)].reset_index(drop=True)
    if rejected.nunique() != info["removed"] or p4.rows_hash(kept) != info["train"]:
        raise ValueError("Period C rows differ from locked selection")
    return kept


def training_plan(seed, budget=300000):
    """Use the exact matched C control for seeds 0–2 at 300k. Other draws use C rows."""
    if seed not in (0, 1, 2) or budget != 300000:
        return p4.history.sample_plan(load_records("train"), seed, budget)
    from dcr.cnn_history_train import plan_digest
    from scripts import cnn_sv35_period_plan as plan

    ref = manifest()["seeds"][str(seed)]
    path = plan.ROOT / "plans" / "C" / f"{seed}.npz"
    if path.is_file():
        draws = plan.archive.unpack(path)
    else:
        rows = (
            p4.load_records("train")
            .sort_values(["player_id", "beatmap_id"])
            .reset_index(drop=True)
        )
        scores, hashes = plan.reference()
        if hashes != manifest()["ha50"]:
            raise ValueError("Unexpected HA50 scores")
        rows["score"] = rows.beatmap_id.map(scores)
        _, sizes, _, drop = plan.masks(rows)
        draws = plan.replay(rows, sizes, drop, seed, ref["steps"][-1])[0]["C"]
    if plan_digest(draws) != ref["digest"]:
        raise ValueError("Unexpected C training schedule")
    return draws
