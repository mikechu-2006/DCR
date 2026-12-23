"""Decompose the previous O >=6 tail with the same A-based skill rule as F.

Both test cohorts use identical third-party performance evidence for a given
pair. No diagnostic feature is used in scoring or validation calibration.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_nocap as p4  # noqa: E402
from scripts import cnn_sv35_nocap_budget_plan as plan, cnn_sv35_nocap_eval as ev  # noqa: E402


def rank_evidence(rows, d, a, b):
    # Top five qualifying indices suffice even when both targets rank among them.
    segments, codes = np.unique(rows.player_id.to_numpy(), return_inverse=True)
    passed = rows.loss.to_numpy(float) <= plan.PASS
    order = np.lexsort((-d, codes))
    order = order[passed[order]]
    counts = np.bincount(codes[order], minlength=len(segments))
    position = np.arange(len(order)) - np.repeat(counts.cumsum()-counts, counts)
    evidence = np.full((len(segments), 5), -1, dtype=int)
    top = position < 5
    evidence[codes[order[top]], position[top]] = order[top]
    np.testing.assert_array_equal(codes[a], codes[b])
    idx = evidence[codes[a]]
    valid = (idx >= 0) & (idx != a[:, None]) & (idx != b[:, None])
    skill = np.sort(np.where(valid, d[idx], -np.inf), axis=1)[:, -3]
    return np.where(np.isfinite(skill), skill, np.nan)


def describe(g, w, rev, big, perfect, account):
    def row(take):
        mass = w[take].sum()
        reverse = w[take] @ rev[take]
        _, codes = np.unique(account[take], return_inverse=True)
        by_account = np.bincount(codes, weights=w[take])
        reversed_by_account = np.bincount(codes, weights=w[take]*rev[take])
        leave = None
        if len(by_account) > 1:
            rates = (reverse-reversed_by_account)/(mass-by_account)
            leave = [float(rates.min()), float(rates.max())]
        return dict(pairs=int(take.sum()), accounts=int(len(np.unique(account[take]))),
                    reversing_accounts=int((reversed_by_account > 0).sum()), leave_account_out=leave,
                    top_reverse_share=float(reversed_by_account.max()/reverse) if reverse else None,
                    reversals=int((rev[take] == 1).sum()), ties=int((rev[take] == .5).sum()),
                    share=float(mass/w.sum()), contribution=float(reverse/(w @ rev)),
                    reverse_rate=float(reverse/mass) if mass else None,
                    large_rate=float(w[take] @ big[take]/mass) if mass else None,
                    perfect_reverse_share=float(w[take] @ (perfect[take]*rev[take])/reverse) if reverse else None)
    return {k: row(mask) for k, mask in dict(all=g >= 0, missing=g == 0, neither=g == 1,
                                            one=g == 2, both=g == 3).items()}


def study(part):
    ds = p4.evaluation(part)
    rows = ds.rows
    frames = p4.ChartCache().frames
    scores, hashes = ev.load_scores(ds, frames, ["O", "A"])
    original = scores["O"]["ensemble"][0]
    gap = np.abs(original[ds.ia]-original[ds.ib])
    use = gap >= 6
    blocks = [ix[np.array(np.triu_indices(len(ix), 1))] for ix in
              rows.groupby("player_id", sort=False).indices.values() if len(ix) >= 2]
    a, b = np.concatenate(blocks, axis=1)[:, use]
    ids = rows.beatmap_id.map(ds.pos).to_numpy()
    np.testing.assert_array_equal(ids[a], ds.ia[use])
    np.testing.assert_array_equal(ids[b], ds.ib[use])
    d = scores["A"]["ensemble"][0][ids]
    skill = rank_evidence(rows, d, a, b)
    group = (np.isfinite(skill).astype(int) + (skill >= d[a]+plan.MARGIN) + (skill >= d[b]+plan.MARGIN))
    flags = plan.easy_flags(rows, pd.Series(scores["A"]["ensemble"][0], index=ds.ids))
    np.testing.assert_array_equal(group == 3, flags[a] & flags[b])
    o = original[ids]
    loss = rows.loss.to_numpy(float)
    diff = np.sign(o[a]-o[b]) * (np.exp(loss[b])-np.exp(loss[a]))
    rev = .5+.5*np.sign(diff)
    high = loss < plan.CAP
    old = ~(high[a] | high[b])
    n = rows.beatmap_id.map(p4.chart_table().notes).to_numpy()
    perfect = abs(6*(n+1)*np.exp(loss)-1) < .005
    account = rows.player_id_base.to_numpy()[a]
    old_n = rows.assign(low=~high).groupby("player_id").low.transform("sum").to_numpy()
    data = dict(files=hashes)
    for name, mask, w in (("new", np.ones(len(a), bool), ds.weight[use]),
                          ("old", old, 2/(old_n[a[old]]-1))):
        data[name] = describe(group[mask], w, rev[mask], diff[mask] >= .01,
                              (perfect[a] & perfect[b])[mask], account[mask])
    # Validate against the capped and uncapped native evaluation sets, including old weights.
    for name, population in (("old", p4.capped.evaluation(part)), ("new", ds)):
        np.testing.assert_array_equal(population.ids, ds.ids)
        delta = original[population.ib]-original[population.ia]
        sel = np.abs(delta) >= 6
        err = .5-np.sign(delta[sel])*(population.y[sel]-.5)
        record = data[name]["all"]
        if record["pairs"] != sel.sum() or record["reversals"] != (err == 1).sum():
            raise ValueError("Wrong reversal cohort")
        np.testing.assert_allclose(record["reverse_rate"], np.average(err, weights=population.weight[sel]),
                                   rtol=0, atol=1e-12)
    return data


if __name__ == "__main__":
    result = {part: study(part) for part in ("val", "test")}
    ev.write(plan.ROOT/"tail.json", result)
    for part, summary in result.items():
        for name in ("old", "new"):
            for key, obs in summary[name].items():
                print(part, name, key, obs["pairs"], obs["reversals"],
                      *(round((obs[k] or 0)*100, 3) for k in ("share", "reverse_rate", "contribution", "large_rate")))
