"""Exploratory sensitivity of the frozen duration comparison to SV and influential mapsets."""
from __future__ import annotations

from copy import copy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_length_test as base  # noqa: E402

OUT = base.RUN
# Post hoc influence diagnostic. Identical exclusions used for both readouts.
H_FAVORED = (292994, 500905, 2342737)
D_FAVORED = (478161, 945496, 1032781)
CELLS = ("SS", "SM", "SL", "MM", "ML", "LL")
BINS = {"seconds": [60,120,180,240,300,360,480], "nps": [9.096009852756197,14,18],
        "ln_fraction": [.1,.3], "od": [7,8]}


def read_sv(f):
    cache = base.rf.data.ChartCache(base.rf.data.CACHE_DIR)
    assert tuple(base.rf.data._SPEC.names[17:19]) == ("sv", "sv_change")
    rows = []
    for i in f.index:
        n = cache.frames[i]
        x = cache.batch([i])[0].numpy()[0, :, :n]
        rows.append((float(x[18].sum())*100/n, np.count_nonzero(np.abs(np.diff(x[17])) > .1)*100/n))
    tab = pd.DataFrame(rows, columns=["sv", "big_sv"], index=f.index)
    tab.to_csv(OUT / "sv.csv")
    return tab


def matched(ds, table, high, delta, keep):
    # Group the two charts jointly regardless of order. Restrict to common support.
    key = np.zeros(len(table), np.int64)
    out = {}
    for name, cuts in BINS.items():
        key = key*(len(cuts)+1) + np.digitize(table[name], cuts, right=True)
        x, y = key[ds.ia], key[ds.ib]
        _, cell = np.unique(np.minimum(x,y)*(key.max()+1)+np.maximum(x,y), return_inverse=True)
        group = cell*2+high
        weight = ds.weight*keep
        mass = np.bincount(group, weight, minlength=2*(cell.max()+1)).reshape(-1, 2)
        sums = np.bincount(group, weight*delta, minlength=mass.size).reshape(-1, 2)
        incl = mass.min(axis=1) > 0
        common = mass[incl].min(axis=1)
        low, hi = np.average(sums[incl]/mass[incl], axis=0, weights=common)
        out[name] = dict(regular=low, frequent=hi, retained=common.sum()/ds.weight[high].sum(),
                         strata=int(incl.sum()))
    return out


def describe(test, f, raw, summary, mode):
    ds = copy(test)
    if mode == "dan":
        m = base.target_mask(test)
        for k in ("ia","ib","account","weight","y"):
            setattr(ds, k, getattr(ds, k)[m])
    loss, prob = base.losses(ds, raw, summary[mode]["scales"])
    masks = base.groups(ds, f)
    a, b = ds.ia, ds.ib
    def touches(flag):
        return flag[a] | flag[b]

    def omit(families):
        return ~touches(np.isin(f.family, families))

    sv = f.sv.to_numpy()
    high = touches(sv >= 1)
    d = {k: loss[p]-loss[q] for k in base.CONTRASTS for p, q in [k.split("-")]}
    signals = {}
    for feat in ("gap_fraction_2", "ln_fraction_2", "peak16_to_mean_2", "both_long", *CELLS):
        for suffix, flag in (("regular", ~high), ("frequent", high)):
            signals[feat+"_"+suffix] = masks[feat] & flag
    both_gap = masks["both_long"] & masks["gap_fraction_2"]
    signals.update(regular=~high, frequent=high, both_frequent=(sv[a]>=1)&(sv[b]>=1),
                   LL_regular_no2342737=masks["LL"] & ~high & omit([2342737]),
                   LL_frequent_no3=masks["LL"] & high & omit(D_FAVORED),
                   frequent_no3=high & omit(D_FAVORED), regular_no3=(~high) & omit(H_FAVORED),
                   all_no3=omit(H_FAVORED), all_no6=omit((*H_FAVORED,*D_FAVORED)),
                   double_gap_long_regular=both_gap & ~high,
                   double_gap_long_frequent=both_gap & high,
                   large=touches(f.big_sv.to_numpy()>=1), LL_no2342737=masks["LL"] & omit([2342737]))
    for cut in (.25, .5, 2, 4):
        signals[f"sv{cut}"] = touches(sv >= cut)
    for key in CELLS:
        signals[key+"_no6"] = masks[key] & omit((*H_FAVORED,*D_FAVORED))
    rows = {}
    for key, mask in signals.items():
        if not mask.any():
            continue
        weight = ds.weight[mask]
        w = weight/weight.sum()
        row = rows[key] = dict(pairs=int(mask.sum()), accounts=len(np.unique(ds.account[mask])),
                               share=weight.sum()/ds.weight.sum(), nll={k: w@v[mask] for k,v in loss.items()},
                               delta={k: w@v[mask] for k,v in d.items()})
        if key in ("regular", "frequent", "large", "frequent_no3", "LL_no2342737", "all_no3"):
            row["ci95"] = base.by_account(ds, mask, d)
            row["loo"] = base.leave_set(ds, mask, f, d["H60-DCR"])
    influence = {k: base.leave_set(ds, masks["LL"], f, v) for k,v in d.items()}
    matching = {k: matched(ds, f, high, d["H60-DCR"], mask) for k,mask in
                (("all", masks["all"]), ("no3", omit(D_FAVORED)))}
    examples = {}
    for bid in (1087088, 1974394, 2160748, 659238, 5058169):
        idx = ds.pos[bid]
        mask = (a==idx)|(b==idx)
        if bid == 5058169:
            mask &= masks["LL"]
        weight = ds.weight[mask]
        def hard(p):
            return float(np.average(np.where(b[mask] == idx, p[mask], 1-p[mask]), weights=weight))
        examples[bid] = dict(pairs=int(mask.sum()), family=int(f.at[bid,"family"]), seconds=f.at[bid,"seconds"],
                             sv=f.at[bid,"sv"], observed=hard(ds.y), group="LL" if bid==5058169 else "all",
                             predicted={k: hard(prob[k]) for k in (*base.MAIN, "T16", "T60")})
    split = {}
    for key in ("regular","frequent"):
        m = signals[key]
        same = (prob["H60"]>.5)==(prob["DCR"]>.5)
        split[key] = {}
        for category, mask in (("same",m&same),("different",m&~same)):
            split[key][category] = dict(share=ds.weight[mask].sum()/ds.weight[m].sum(),
                                        contribution=ds.weight[mask]@d["H60-DCR"][mask]/ds.weight[m].sum())
    for group in ["all", *CELLS]:
        parts = [rows[("" if group=="all" else group+"_")+k] for k in ("regular","frequent")]
        val = sum(p["delta"]["H60-DCR"]*p["share"] for p in parts)
        np.testing.assert_allclose(val,summary[mode]["groups"][group]["contribution"]["H60-DCR"],atol=1e-12,rtol=0)
    # Direction within pairs where just one chart has frequent speed changes.
    single = (sv[a]>=1) != (sv[b]>=1)
    bias = {}
    for k, mask in (("all",single), ("long",single & masks["both_long"]),
                    ("short",single & ~masks["both_long"]), ("no3",single & omit(D_FAVORED))):
        def chance(p):
            return float(np.average(np.where(sv[b[mask]]>=1,p[mask],1-p[mask]), weights=ds.weight[mask]))
        bias[k] = dict(pairs=int(mask.sum()), observed=chance(ds.y),
                       predictions={arm:chance(prob[arm]) for arm in (*base.MAIN,"T16","T60")})
    return dict(groups=rows, ll_influence=influence, examples=examples, matched=matching, direction=split,
                single_frequent_harder=bias)


if __name__ == "__main__":
    test, _, _, _, _, raw, f, _ = base.load_scores(False)
    f = f.join(read_sv(f), validate="one_to_one")
    summary = json.loads((OUT/"summary.json").read_text())
    out = dict(frequent_charts=int((f.sv>=1).sum()), bins=BINS, influential_H=H_FAVORED, influential_D=D_FAVORED)
    for mode in ("dan","full"):
        out[mode] = describe(test, f, raw, summary, mode)
        print(mode,out[mode]["matched"], flush=True)
    base.rf.train.dump(OUT/"patterns.json",out)
