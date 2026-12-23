"""Local-only held-out replay diagnostic for the supervised ablations.

No replay paths, names or outcomes are needed on any training server.
Use after cnn_sv35_equiv_collect.sh and the original local replay probe.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4, cnn_sv35_relative as rel, cnn_sv35_raster as raster
from dcr.cnn_sv35_c2 import C2NoSV
from scripts import cnn_sv35_equiv_summary as equiv, cnn_sv35_note_scores as notes
from scripts import cnn_sv35_replay_summary as replay

PRIVATE = replay.OUT / "equiv"
ARMS = ("H60", "M", *equiv.NEW)


def events_input(row):
    x = raster._events(p4.history.OSU_DIR / f"{row.Index}.osu", row.checksum, row.notes)
    encoded, mass = rel.encode(x)
    times, _, _ = rel.event_features(x)
    idx = np.searchsorted(times, x[:, 0])
    np.testing.assert_equal(np.bincount(idx, minlength=len(times)), mass)
    args = (torch.from_numpy(encoded[None]), torch.zeros(1),
            torch.from_numpy(mass[None]), torch.tensor([len(times)]))
    return args, idx


@torch.inference_mode()
def get_scores(code, seed, charts, stats):
    # The old note score archives were built from the locked length checkpoints.
    if code in equiv.BASE:
        with np.load(replay.OUT / f"{code}_{seed}.npz", allow_pickle=False) as f:
            return {i: f[str(i)] for i in charts.index}
    folder = equiv.ROOT / code / str(seed) / "joint"
    record = json.loads((folder / "result.json").read_text())
    ck = (folder / "final.pt").read_bytes()
    digest = hashlib.sha256(ck).hexdigest()
    if digest != record["files"]["final.pt"]:
        raise ValueError("Model checkpoint mismatch")
    path = PRIVATE / f"{code}_{seed}_{digest}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) == set(map(str, charts.index)):
                return {i: f[str(i)] for i in charts.index}
    cls = (notes.train.NoSV if code in equiv.AUGMENTED
           else rel.RelativeNoSV if code.endswith("T") else C2NoSV)
    model = cls(record["config"]["arm"], seed, stats).eval()
    data = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    if data["config"] != record["config"]:
        raise ValueError("Wrong configuration")
    model.load_state_dict(data["model"])
    values = {}
    for row in charts.itertuples():
        args, idx = (events_input(row) if code.endswith("T")
                     else notes.chart(row, stats["scaler"]))
        # r precedes the OD readout. Each original key gets the score of its token.
        _, out = model(*args, return_details=True)
        r = out["r"][0].numpy()[idx]
        if not np.isfinite(r).all() or len(r) != row.notes:
            raise ValueError("Missing onset predictions")
        values[row.Index] = r
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, **{str(k): v for k, v in values.items()})
    tmp.replace(path)
    print("Verified", code, seed, len(values), flush=True)
    return values


def run():
    PRIVATE.mkdir(exist_ok=True, mode=0o700)
    torch.set_num_threads(3)
    stats = json.loads((notes.ROOT / "stats.json").read_text())
    state = equiv.progress(equiv.ROOT)
    seeds = [s for s in equiv.SEEDS if all(state[k][s] == "published" for k in equiv.NEW)]
    charts = p4.chart_table().query("split != 'train'")
    with np.load(replay.OUT / "timing_110.npz", allow_pickle=False) as f:
        errors = {int(i): f[i] for i in f.files if int(i) in charts.index}
    charts = charts.loc[list(errors)]
    vals = {f"{a}_{s}": get_scores(a, s, charts, stats)
            for s in equiv.SEEDS for a in ARMS
            if a in equiv.BASE or state[a][s] == "published"}
    if not seeds:
        print("Cached available models. No common seed yet.")
        return
    records = []
    for row in charts.itertuples():
        ev = raster._events(p4.history.OSU_DIR / f"{row.Index}.osu", row.checksum, row.notes)
        preds = {k: d[row.Index] for k, d in vals.items() if int(k[-1]) in seeds}
        if len(seeds) == 3:
            for a in ARMS:
                preds[a + "_mean"] = np.mean([preds[f"{a}_{s}"] for s in seeds], axis=0)
        for err in errors[row.Index]:
            metrics = replay.compare(ev, err, preds, 4, 110)
            if metrics is None:
                continue
            for prefix in ("", "equal_nps_"):
                if prefix and not metrics["pairs"]:
                    continue
                for suffix in ("", "_sd"):
                    for arm in ARMS:
                        metrics[f"{prefix}{arm}_single{suffix}"] = np.mean(
                            [metrics[f"{prefix}{arm}_{s}{suffix}"] for s in seeds])
                    for a, b in equiv.PAIRS:
                        metrics[f"{prefix}delta_{a}_{b}{suffix}"] = (
                            metrics[f"{prefix}{a}_single{suffix}"] - metrics[f"{prefix}{b}_single{suffix}"])
            records.append(dict(chart=row.Index, set_id=row.beatmapset_id, **metrics))
    out = replay.summary(records)
    if (out["plays"], out["charts"], out["windows"], out["pairs"]) != (331, 102, 12768, 8574):
        raise ValueError("Inconsistent local action sample")
    if len(seeds) == 3:
        ref = json.loads((replay.OUT / "summary_110_4.json").read_text())["outside_train"]
        for k in ("H60_single", "M_single", "NPS", "H60_single_sd", "equal_nps_M_single_sd"):
            np.testing.assert_equal(out[k][0], ref[k][0])
    for a in ARMS:
        print(a, out[a+"_single"], out[a+"_single_sd"], out["equal_nps_"+a+"_single_sd"])
    (PRIVATE / "matched.json").write_text(
        json.dumps(dict(seeds=seeds, outside_train=out), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    run()
