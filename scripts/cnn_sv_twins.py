"""Check same-note charts with differing scroll speed on P4 development data."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/cnn_p4"
OUT = RUN / "sv_const_audit"


def keys(bid):
    text = (ROOT / f"data/osu_cache/{bid}.osu").read_text(
        encoding="utf-8-sig", errors="replace"
    )
    notes = []
    for line in text.split("[HitObjects]")[1].strip().splitlines():
        if line.strip().startswith("["):
            break
        if not line.strip() or line.startswith("//"):
            continue
        hit = line.split(",")
        end = int(hit[5].split(":")[0]) if int(hit[3]) & 128 else 0
        notes.append((int(hit[0]), int(hit[2]), end))
    return tuple(sorted(notes))


def summary(p):
    if p.empty:
        return {"n": 0}
    diff = 100 * (p.acc_flat - p.acc_sv)
    return dict(
        n=len(p),
        users=p.player_id_base.nunique(),
        charts=p.bid_sv.nunique(),
        sv_lower=int((diff > 0).sum()),
        only_flat=int(((p.acc_sv < 0.965) & (p.acc_flat >= 0.965)).sum()),
        only_sv=int(((p.acc_sv >= 0.965) & (p.acc_flat < 0.965)).sum()),
        sv_mean=100 * float(p.acc_sv.mean()),
        flat_mean=100 * float(p.acc_flat.mean()),
        gap_mean=float(diff.mean()),
        gap_median=float(diff.median()),
        median_days=float(
            (p.time_sv - p.time_flat).abs().median() / pd.Timedelta(days=1)
        ),
    )


def main():
    f = pd.read_csv(RUN / "sv_filter/features.csv", index_col="beatmap_id").join(
        pd.read_csv(RUN / "input_od.csv", index_col="beatmap_id")[["od"]]
    )
    rows = pd.read_parquet(
        ROOT / "data/processed/cnn_p4_fixed180_a995_s1.parquet",
        filters=[("split", "in", ["train", "val"])],
        columns=["player_id", "player_id_base", "beatmap_id", "loss", "timestamp"],
    )
    assert set(f.index) == set(rows.beatmap_id)
    rows["acc"] = 1 - np.exp(rows.loss.astype(float))
    indexed = rows.rename(columns={"timestamp": "time", "beatmap_id": "bid"}).set_index(
        "bid", drop=False
    )
    candidates = []
    matched = []
    for _, group in f.groupby(["n_frames", "notes", "od", "split"]):
        sv = group.index[group.big_changes > 0]
        flat = group.index[group.sv_range == 0]
        if not len(sv) or not len(flat):
            continue
        sequences = {i: keys(i) for i in [*sv, *flat]}
        for i in sv:
            for j in flat:
                if not sequences[i] or sequences[i] != sequences[j]:
                    continue
                pair = indexed.loc[[i]].merge(
                    indexed.loc[[j]],
                    on=["player_id", "player_id_base"],
                    suffixes=("_sv", "_flat"),
                    validate="one_to_one",
                )
                candidates.append(
                    dict(
                        sv=int(i), flat=int(j), notes=len(sequences[i]), **summary(pair)
                    )
                )
                if len(pair):
                    matched.append(pair)
    p = pd.concat(matched, ignore_index=True)
    report = dict(
        candidates=candidates,
        all=summary(p),
        sv_earlier=summary(p[p.time_sv < p.time_flat]),
        flat_earlier=summary(p[p.time_sv > p.time_flat]),
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "twins.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(candidates), report["all"], report["sv_earlier"], report["flat_earlier"])
    print([row for row in candidates if row["sv"] == 4057358])


if __name__ == "__main__":
    main()
