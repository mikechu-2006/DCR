"""P4 validation. Paired OD contrasts with and without explicit tempo, by seed and chart group."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_summary as rf, cnn_dan_summary as dan  # noqa: E402
from scripts.cnn_dan_diagnostics import PRIOR_SETS  # noqa: E402

ROOT = rf.base.data.RUN_DIR / "rf15"


def measure(ds, diffs, mask):
    accounts, codes = np.unique(ds.account[mask], return_inverse=True)
    w = ds.weight[mask]
    view = SimpleNamespace(account=codes, weight=w)
    out = dict(pairs=len(w), accounts=len(accounts), share=float(w.sum()/ds.weight.sum()))
    for key, delta in diffs.items():
        report = rf.base.paired_contrast(view, delta[:, mask], np.zeros(len(w), dtype=bool))
        out[key] = {k: report[k] for k in ("mean", "by_seed", "ci_95")}
    return out


def load_data(sets, seed_list, matched):
    old = rf.old
    legacy, _, lengths, _, old_loss = dan.read_results(old.OUTPUT, seed_list, sets, old.OD_TABLE)
    common, runs, n, _, new_loss = rf.read_results(ROOT, seed_list, sets, old.OD_TABLE, old.OUTPUT)
    if not np.array_equal(lengths, n) or any(legacy[k] != common[k] for k in
            ("split_sha256", "cache_sha256", "od_sha256", "scaler", "max_frames")):
        raise ValueError("Archived data or training settings mismatch")
    if matched:
        metrics = {k: {"zero_od": []} for k in sets}
        for k in sets:
            new_loss[k]["zero_od"] = []
        for seed in seed_list:
            directory = ROOT / "od_control" / str(seed)
            ctrl = rf.load_row(directory, seed, "S", "warm")
            ref = rf.load_row(ROOT / str(seed) / "S" / "warm", seed, "S", "warm")
            if (ctrl["od_input"] != "zero" or ctrl["init_sha256"] != runs[seed]["init_sha256"]
                    or ctrl["probes"][0] != ref["probes"][0] or any(ctrl[k] != ref[k] for k in common)):
                raise ValueError("Zero OD control not matched")
            rf.read_scores(directory, dict(ctrl, arm="zero_od"), sets, lengths, metrics, new_loss)
    for name in sets:
        np.testing.assert_array_equal(new_loss[name]["no_tempo"], old_loss[name]["p2_no_tempo"])
    return old_loss, new_loss, lengths


def summarize(matched=False):
    base = rf.base
    val = base.validation_set(base.development_rows())
    sets = dict(dan=rf.target_set(val, .965), validation=val)
    old_loss, new_loss, lengths = load_data(sets, base.SEEDS, matched)
    nps, families = base.validation_features(val, lengths, base.data.RUN_DIR / "val_features.csv")
    od = pd.read_csv(rf.old.OD_TABLE, float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True).loc[val.ids, "od"].to_numpy()
    output = dict(split="val", seeds=list(base.SEEDS), scale=.4, target=.965, matched=matched,
                  prior_sets=PRIOR_SETS, reference="zero_od" if matched else "no_tempo",
                  notes=["Effects are OD input minus no OD, negative favors OD.",
                         "Interaction equals OD effect without tempo minus OD effect with tempo.",
                         "All coefficients beta fixed at the overall validation fit of each model and readout.",
                         "Account intervals omit retraining uncertainty. Mapset sensitivity does not refit beta.",
                         "The archived no_tempo arm had 20 input slots, S has 15. zero_od and S use the same shape."],
                  readouts={})
    for name, ds in sets.items():
        old, new = old_loss[name], new_loss[name]
        with_tempo = np.subtract(old["p2_od_input"], old["p2_base"])
        no_tempo = np.subtract(new["S"], new[output["reference"]])
        diffs = dict(tempo=with_tempo, no_tempo=no_tempo, interaction=no_tempo - with_tempo)
        if matched:
            diffs["zero_minus_legacy"] = np.subtract(new["zero_od"], new["no_tempo"])
        high = base.group_masks(ds, lengths, nps)["both_long_high"]
        same = rf.masks_for_od(ds, rf.old.OD_TABLE)["same_od"]
        prior = np.isin(families, PRIOR_SETS)
        keep = ~(prior[ds.ia] | prior[ds.ib])
        masks = dict(all=np.ones(len(ds.y), dtype=bool), both_long_high=high, other_pairs=~high,
                     same_od=same, different_od=~same, long_high_same_od=high & same,
                     long_high_different_od=high & ~same, no_prior_sets=keep, prior_sets=~keep,
                     od_gap_gt_one=np.abs(od[ds.ia] - od[ds.ib]) > 1)
        loo = {k: base.family_sensitivity(ds, v.mean(0), families) for k, v in diffs.items()}
        for key in ("interaction", "no_tempo"):
            for family in loo[key]["most_influential"]:
                hit = families == family["beatmapset_id"]
                masks[f"touches_{family['beatmapset_id']}"] = hit[ds.ia] | hit[ds.ib]
        # Diagnostic only. Select high-leverage families on the same validation outcomes.
        top = [x["beatmapset_id"] for x in loo["interaction"]["most_influential"]]
        for count in (2, 5):
            unusual = np.isin(families, top[:count])
            masks[f"without_top_{count}_posthoc"] = ~(unusual[ds.ia] | unusual[ds.ib])
        map_loo = {}
        for k, v in diffs.items():
            row = base.family_sensitivity(ds, v.mean(0), np.asarray(ds.ids))
            map_loo[k] = [dict(beatmap_id=i["beatmapset_id"],
                               beatmapset_id=int(families[ds.pos[i["beatmapset_id"]]]),
                               without=i["without"]) for i in row["most_influential"]]
        groups = {key: measure(ds, diffs, mask) for key, mask in masks.items()}
        output["readouts"][name] = dict(coverage=ds.coverage, groups=groups, leave_one_mapset_out=loo,
                                           influential_charts=map_loo, posthoc_sets=top)
        for key, row in groups.items():
            print(name, key, row["pairs"], round(row["share"], 4), *(round(row[k]["mean"], 6) for k in diffs),
                  [round(v, 6) for v in row["interaction"]["by_seed"]])
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", action="store_true", help="Use 15-input zero OD checkpoints when available")
    options = parser.parse_args()
    filename = "od_interaction_matched.json" if options.matched else "od_interaction.json"
    rf.base.dump(ROOT / filename, summarize(options.matched))
