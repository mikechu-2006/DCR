"""What changed just from filtering? Re-score archived models without any forward passes."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_data as history, cnn_p4 as p4  # noqa: E402
from dcr.cnn_history_eval import EvalSet, validation_set, development_rows  # noqa: E402
from scripts.cnn_length_reference import reference  # noqa: E402
from scripts.cnn_sv35_length import ROOT as RUN, duration_masks, CELLS  # noqa: E402

OLD = history.RUN_DIR / "rf15"


def compare_archived():
    """Isolate the mix and scale effects with the old SV-input models held fixed."""
    val0 = validation_set(development_rows())
    test0 = EvalSet(history.load_records(), "test")
    val, test = p4.evaluation("val"), p4.evaluation("test")
    prediction = OLD / "length_test" / "scores.csv"
    audit = json.loads(prediction.with_name("predict.json").read_text())
    if history._sha256(prediction) != audit["outputs"]:
        raise ValueError("Wrong old predictions")
    tab = pd.read_csv(prediction, float_precision="round_trip").query("split == 'test'")
    tab = tab.set_index("beatmap_id", verify_integrity=True).loc[test0.ids]
    frames = history.ChartCache(history.CACHE_DIR).frames
    if tab.n_frames.tolist() != [frames[i] for i in test0.ids]:
        raise ValueError("Grid changed")
    which = np.isin(test0.ids, test.ids)
    kept = which[test0.ia] & which[test0.ib]
    if kept.sum() != len(test.y):
        raise ValueError("Survivor mismatch")
    masks = duration_masks(test, [frames[i] for i in test.ids])
    out = []
    for name, digest in audit["checks"]["models"].items():
        arm, seed = name.split("_")
        folder = OLD / seed / arm
        result = json.loads((folder / "result.json").read_text())
        if (digest != result["checkpoint_sha256"] or
                history._sha256(folder / "val_scores.csv") != result["val_scores_sha256"]):
            raise ValueError("Validation/test checkpoint mismatch")
        validation = pd.read_csv(folder / "val_scores.csv", index_col=0, float_precision="round_trip").score
        beta0 = val0.evaluate(validation.to_dict())["beta"]
        beta1 = val.evaluate(validation.loc[val.ids].to_dict())["beta"]
        old = test0.losses(tab[name].to_numpy(), beta0)
        d = tab.loc[test.ids, name].to_numpy()
        now = test.losses(d, beta1)
        out.append(dict(arm=arm, seed=int(seed), beta_old=beta0, beta_new=beta1,
                        original=np.average(old, weights=test0.weight),
                        excluded=np.average(old[~kept], weights=test0.weight[~kept]),
                        kept=np.average(old[kept], weights=test0.weight[kept]),
                        reweighted=np.average(test.losses(d, beta0), weights=test.weight),
                        **{k: np.average(now[masks[k]], weights=test.weight[masks[k]])
                           for k in ("all", *CELLS, "any_short", "both_long")}))
    result = pd.DataFrame(out)
    result.to_csv(RUN / "archived_cnn.csv", index=False)
    print(result.groupby("arm").mean().T.round(6))


def sunny():
    """Account for every nat of the Sunny versus DCR gap on the excluded pairs."""
    val = validation_set(development_rows(legacy=True), legacy=True)
    test = EvalSet(history.load_records(history.LEGACY_SPLIT), "test")
    _, dcr, _ = reference(val, test.ids)
    sunny = pd.read_csv(ROOT / "results/report/chart_scores.csv", index_col=0).loc[test.ids, "sunny"]
    study = json.loads((RUN / "reference/summary.json").read_text())["full"]
    beta = study["original_scales"]
    meta = pd.read_csv(p4.CHARTS, index_col=0).loc[test.ids]
    drop = meta.excluded.to_numpy()
    a, b = test.ia, test.ib
    ca, cb = drop[a], drop[b]
    removed = ca | cb
    w = test.weight
    share = ca.astype(int) + cb.astype(int)
    gap = test.losses(sunny.to_numpy(), beta["Sunny"]) - test.losses(dcr.DCR.to_numpy(), beta["DCR"])
    expected = study["comparison"]["all"]["excluded"]["gap"]
    np.testing.assert_allclose(np.average(gap[removed], weights=w[removed]), expected)
    # Split credit equally if both charts are excluded.
    def allocate(v):
        x = w * v / np.maximum(1, share)
        return (np.bincount(a, weights=x*ca, minlength=len(meta))
                + np.bincount(b, weights=x*cb, minlength=len(meta)))
    out = meta.copy()
    out["weight_share"] = allocate(1) / w[removed].sum()
    out["contribution"] = allocate(gap) / w.sum()
    out = out.loc[out.excluded].sort_values("contribution", ascending=False)
    np.testing.assert_allclose(out.contribution.sum(), expected*w[removed].sum()/w.sum())
    out.to_csv(RUN / "excluded_sunny.csv")
    print(out[["beatmapset_id", "weight_share", "contribution"]].head(8))
    single = ca ^ cb
    side = cb[single].astype(np.float64)*2 - 1
    y = np.where(cb[single], test.y[single], 1-test.y[single])
    weight = w[single]
    data = dict(single_pairs=int(single.sum()), both_pairs=int((ca & cb).sum()),
                excluded_contribution=float(out.contribution.sum()),
                observed_harder=float(np.average(y, weights=weight)))
    for name, scores in (("Sunny", sunny.to_numpy()), ("DCR", dcr.DCR.to_numpy())):
        logit = beta[name] * side * (scores[b[single]] - scores[a[single]])
        data[name] = dict(predicted_harder=float(np.average(expit(logit), weights=weight)),
                          accuracy=float(np.average(((np.sign(logit)+1)/2) == y, weights=weight)))
    print(data)
    (RUN / "excluded_gap.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    sunny()
    compare_archived()
