#!/usr/bin/env python
"""Is the learned prefix correction s_i a stamina term?

Inputs
  <scores>/cores_<split>.parquet   per-core d_i, s_i dumped by dump_prefix_scores.py
  <scores>/charts_<split>.parquet  per-chart summaries of the same
  data/processed/chart_user_tags_1k.parquet   player-voted chart tags

Outputs
  <out>/stamina_tags.json
  <out>/stamina_tags.png

The four questions
  1. level   : do stamina-tagged charts have a higher mean_i s_i?
               raw, covariate-adjusted (d_mean, d_std, log n_cores, star, bpm),
               and nearest-neighbour matched on (d_mean, log n_cores, star).
  2. lift    : does s raise their chart score?  peak_lift = max(d+s) - max(d),
               and the standardised x_S - x_E2 shift.
  3. profile : is the within-chart shape of s_i different (steeper, later peak)?
  4. what it is: within-chart regression s ~ 1 + position + d, and corr(s, d).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COV = ["d_mean", "d_std", "logn", "star", "bpm"]
TAG_COLS = ["streams/stamina", "jumps/stamina"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", default="results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1_cloud/prefix_s/cores")
    ap.add_argument("--run", default="results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1_cloud")
    ap.add_argument("--tags", default="data/processed/chart_user_tags_1k.parquet")
    ap.add_argument("--vocab", default="data/processed/chart_user_tag_vocab_1k.csv")
    ap.add_argument("--out", default="results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1_cloud/stamina_tags")
    ap.add_argument("--boot", type=int, default=2000)
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- #
def load_tag_sets(tags_path: str, vocab_path: str):
    tags = pd.read_parquet(tags_path)
    tags["tag_name"] = tags["tag_name"].astype(str)
    voc = pd.read_csv(vocab_path)
    names = {int(r.tag_id): str(r["name"]) for _, r in voc.iterrows()}
    sets: dict[str, set] = {}
    for tid, g in tags.groupby("tag_id"):
        sets.setdefault(names.get(int(tid), str(tid)), set()).update(g.beatmap_id.tolist())
    stamina = set().union(*[sets[k] for k in sets if "stamina" in k])
    votes = tags[tags.tag_name.str.contains("stamina")].groupby("beatmap_id")["count"].sum()
    return tags, sets, stamina, votes


def load_charts(root: Path, split: str):
    c = pd.read_parquet(root / f"charts_{split}.parquet")
    c["logn"] = np.log(c.n_cores)
    return c


def ols_resid(y, X):
    X = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta, beta


def boot_ci(v, n_boot, rng, stat=np.mean):
    n = len(v)
    if n < 2:
        return [float("nan"), float("nan")]
    bs = stat(v[rng.integers(0, n, size=(n_boot, n))], axis=1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def matched(c, mask, rng, cols=("d_mean", "logn", "star"), n_boot=2000):
    Z = c[list(cols)].to_numpy(float)
    Z = (Z - Z.mean(0)) / Z.std(0)
    y = c.s_mean.to_numpy(float)
    tr, ct = np.where(mask)[0], np.where(~mask)[0]
    diffs = np.empty(len(tr))
    for k, i in enumerate(tr):
        d2 = ((Z[ct] - Z[i]) ** 2).sum(1)
        cand = ct[np.isclose(d2, d2.min())]
        diffs[k] = y[i] - y[int(rng.choice(cand))]
    return float(diffs.mean()), boot_ci(diffs, n_boot, rng)


def level(c, mask, resid, sd, rng, n_boot):
    y = c.s_mean.to_numpy(float)
    out = {"n_tag": int(mask.sum()), "n_other": int((~mask).sum()),
           "mean_tag": float(y[mask].mean()), "mean_other": float(y[~mask].mean()),
           "raw": float(y[mask].mean() - y[~mask].mean()),
           "raw_ci": [float(x) for x in boot_ci(y[mask] - y[~mask].mean(), n_boot, rng)],
           "mwu_p_greater": float(stats.mannwhitneyu(y[mask], y[~mask], alternative="greater").pvalue)}
    r = resid / sd
    adj = float(r[mask].mean() - r[~mask].mean())
    se = float(np.sqrt(r[mask].var(ddof=1) / mask.sum() + r[~mask].var(ddof=1) / (~mask).sum()))
    out.update({"adj_sd": adj, "adj_sd_se": se, "adj_sd_ci": [adj - 1.96 * se, adj + 1.96 * se]})
    m, mci = matched(c, mask, rng, n_boot=n_boot)
    out["matched"], out["matched_ci"] = m, mci
    return out


def centred_profile(cores, mask_map, n_bins=10):
    """Mean s by within-chart position bin, after removing each chart's mean."""
    sub = cores
    g = sub.groupby("beatmap_id", sort=False)
    frac = g.cumcount().to_numpy() / np.maximum(g.beatmap_id.transform("size").to_numpy() - 1, 1)
    bin_id = np.minimum((frac * n_bins).astype(int), n_bins - 1)
    s = sub.s.to_numpy(float)
    s_c = s - g.s.transform("mean").to_numpy()
    tag = sub.beatmap_id.map(mask_map).to_numpy(bool)
    return {name: s_c[tag if name == "tag" else ~tag] for name in ("tag", "other")}, bin_id, s, s_c, tag


def within_chart_model(cores):
    rows = []
    for bid, g in cores.groupby("beatmap_id"):
        g = g.sort_values("core_idx")
        s = g.s.to_numpy(float)
        d = g.d.to_numpy(float)
        n = len(s)
        if n < 40 or s.std() == 0:
            continue
        t = np.arange(n) / (n - 1)
        X = np.column_stack([np.ones(n), t, d])
        b, *_ = np.linalg.lstsq(X, s, rcond=None)
        r2 = 1 - ((s - X @ b) ** 2).sum() / ((s - s.mean()) ** 2).sum()
        roll = pd.Series(d).rolling(5, center=True, min_periods=3).mean().to_numpy()
        m = ~np.isnan(roll)
        rows.append({"beatmap_id": int(bid), "n": n, "r2": r2, "b_pos": b[1], "b_d": b[2],
                     "corr_sd": float(np.corrcoef(s, d)[0, 1]),
                     "corr_spike": float(np.corrcoef(s[m], (d - roll)[m])[0, 1])})
    return pd.DataFrame(rows)


def peak_lift(cores):
    return (cores.assign(r=cores.d + cores.s).groupby("beatmap_id")
            .apply(lambda g: g.r.max() - g.d.max(), include_groups=False).rename("peak_lift"))


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    a = parse_args(argv)
    rng = np.random.default_rng(0)
    root, run, out = Path(a.scores), Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tags, sets, stamina, votes = load_tag_sets(a.tags, a.vocab)
    report = {"tag_sets": sorted(k for k in sets if "stamina" in k),
              "n_stamina_charts_all_modes": len(stamina),
              "stamina_votes": {"median": float(votes.median()), "max": float(votes.max())}}

    # ---- level tests ----
    for split in ["train", "val", "test"]:
        c = load_charts(root, split)
        mask = c.beatmap_id.isin(stamina).to_numpy()
        X = c[COV].fillna(c[COV].mean()).to_numpy(float)
        resid, beta = ols_resid(c.s_mean.to_numpy(float), X)
        rep = level(c, mask, resid, c.s_mean.std(), rng, a.boot)
        rep["cov_coef"] = dict(zip(["const"] + COV, np.round(beta, 4).tolist()))
        report[split] = rep

    # ---- lift and score shift on test ----
    c = load_charts(root, "test")
    cores = pd.read_parquet(root / "cores_test.parquet")
    mask = c.beatmap_id.isin(stamina).to_numpy()
    c = c.merge(peak_lift(cores), left_on="beatmap_id", right_index=True, how="left")
    tag_map = dict(zip(c.beatmap_id, mask))
    rep = report["test"]
    for col in ("peak_lift", "s_half_delta", "s_slope_t", "corr_s_t"):
        m, o = c.loc[c.beatmap_id.isin(stamina), col], c.loc[~c.beatmap_id.isin(stamina), col]
        rep[f"{col}_tag"], rep[f"{col}_other"] = float(m.mean()), float(o.mean())
        rep[f"{col}_mwu_p"] = float(stats.mannwhitneyu(m, o, alternative="greater").pvalue)

    xs = pd.read_parquet(run / "prefix_s" / "x_s_test.parquet").set_index("beatmap_id")
    xe = pd.read_parquet(run / "x_e2_threshold_test.parquet").set_index("beatmap_id")
    j = xs.join(xe, lsuffix="_s", rsuffix="_e2", how="inner")
    j["shift"] = (j.x_s - j.x_s.mean()) / j.x_s.std() - (j.x_e2 - j.x_e2.mean()) / j.x_e2.std()
    j["stam"] = j.index.isin(stamina)
    m, o = j.loc[j.stam, "shift"], j.loc[~j.stam, "shift"]
    rep["score_shift"] = {"tag": float(m.mean()), "other": float(o.mean()),
                          "diff": float(m.mean() - o.mean()),
                          "mwu_p": float(stats.mannwhitneyu(m, o, alternative="greater").pvalue),
                          "corr_xs_xe2": float(j.x_s.corr(j.x_e2))}

    # ---- profile ----
    prof, bin_id, s_raw, s_c, tag_row = centred_profile(cores, tag_map)
    prof_out = {}
    for name in ("tag", "other"):
        sel = tag_row if name == "tag" else ~tag_row
        raw = np.array([s_raw[sel & (bin_id == b)].mean() for b in range(10)])
        cen = np.array([s_c[sel & (bin_id == b)].mean() for b in range(10)])
        cis = np.array([boot_ci(s_c[sel & (bin_id == b)], 400, rng) for b in range(10)])
        prof_out[name] = {"raw": raw.tolist(), "centred": cen.tolist(),
                          "lo": cis[:, 0].tolist(), "hi": cis[:, 1].tolist()}
    rep["profile"] = prof_out

    # ---- what s is, within chart ----
    wc = within_chart_model(cores)
    wc.to_parquet(out / "within_chart.parquet", index=False)
    rep["within_chart"] = {k: float(wc[k].median()) for k in ("r2", "b_pos", "b_d", "corr_sd", "corr_spike")}

    # ---- per-tag adjusted effect ----
    for split in ["train", "test"]:
        cc = load_charts(root, split)
        Xc = cc[COV].fillna(cc[COV].mean()).to_numpy(float)
        res, _ = ols_resid(cc.s_mean.to_numpy(float), Xc)
        sd = cc.s_mean.std()
        rows = []
        for name, ids in sets.items():
            mm = cc.beatmap_id.isin(ids).to_numpy()
            if mm.sum() < 40:
                continue
            rows.append({"tag": name, "n": int(mm.sum()),
                         "adj_sd": float((res[mm].mean() - res[~mm].mean()) / sd),
                         "raw_sd": float((cc.s_mean[mm].mean() - cc.s_mean[~mm].mean()) / sd)})
        report[f"per_tag_{split}"] = sorted(rows, key=lambda r: -r["adj_sd"])

    # ---- example: beatmapsets/1098451 ----
    ex = {}
    for bid in (2295003, 2295007):
        g = cores[cores.beatmap_id == bid].sort_values("core_idx")
        if not len(g):
            continue
        row = c[c.beatmap_id == bid].iloc[0]
        ex[int(bid)] = {
            "version": str(row.version), "star": float(row.star), "bpm": float(row.bpm),
            "secs": float(row.secs), "n_cores": int(row.n_cores),
            "s_mean": float(row.s_mean), "pct_s_mean": float((c.s_mean < row.s_mean).mean() * 100),
            "s_slope_t": float(row.s_slope_t), "pct_s_slope": float((c.s_slope_t < row.s_slope_t).mean() * 100),
            "d_mean": float(row.d_mean), "peak_lift": float(row.peak_lift),
            "t": (g.t_ms.to_numpy(float) / 1000).round(1).tolist(),
            "s": g.s.to_numpy(float).round(4).tolist(),
            "d": g.d.to_numpy(float).round(4).tolist(),
        }
    report["example_1098451"] = ex

    # ---- figure ----
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    ax = axes[0, 0]
    x = np.arange(10) + 0.5
    for name, col, lab in (("tag", "C3", f"stamina tag (n={int(mask.sum())})"),
                           ("other", "C0", f"rest (n={int((~mask).sum())})")):
        ax.plot(x, prof_out[name]["centred"], "-o", color=col, label=lab)
        ax.fill_between(x, prof_out[name]["lo"], prof_out[name]["hi"], color=col, alpha=0.18)
    ax.set_xlabel("position within chart (decile)")
    ax.set_ylabel("s minus chart mean")
    ax.set_title("test: within-chart s profile")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for name, col in (("tag", "C3"), ("other", "C0")):
        ax.plot(x, prof_out[name]["raw"], "-o", color=col, label=name)
    ax.set_xlabel("position within chart (decile)")
    ax.set_ylabel("mean s")
    ax.set_title("test: raw s profile")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    for ax, bid in zip(axes[1], (2295003, 2295007)):
        if bid not in ex:
            continue
        e = ex[bid]
        t = np.array(e["t"]) / 60.0
        ax.plot(t, e["s"], color="C3", lw=1.2, label="s")
        ax.plot(t, e["d"], color="C0", lw=1.0, alpha=0.75, label="d")
        ax.set_title(f"{bid}  {e['version']}  (star {e['star']:.2f})")
        ax.set_xlabel("minutes")
        ax.set_ylabel("score")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3)
        ax.text(0.02, 0.97, f"mean s {e['s_mean']:.2f}  (p{e['pct_s_mean']:.0f})",
                transform=ax.transAxes, va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "stamina_tags.png", dpi=150)
    (out / "stamina_tags.json").write_text(json.dumps(report, indent=1))

    slim = {k: report[k] for k in ("train", "val", "test")}
    print(json.dumps(slim, indent=1))
    print("score_shift", json.dumps(rep["score_shift"]))
    print("within_chart", json.dumps(rep["within_chart"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
