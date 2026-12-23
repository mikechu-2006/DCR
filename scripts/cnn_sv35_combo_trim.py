"""Read-only train/val audit of HA50 segment selection followed by easy-chart trimming."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_exp_filter as study, cnn_sv35_curve_gaps as curve  # noqa: E402

OUT = study.OUT.with_name("combo_trim.json")
BANDS = ["0-1", "1-2", "2-3", "3-4", "4-5", "5-6", "6+", "3-6", "all", "dan", "near", "high", "L6+", "L3-6"]


def alternative(rows, part):
    if part not in ("train", "val"):
        raise ValueError(part)
    scores, hashes = [], []
    for seed, path in enumerate(curve.DIRS):
        meta = json.loads((path / "result.json").read_text())
        src = path / f"{part}_scores.csv"
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        assert meta["files"][src.name] == digest
        assert meta["config"]["seed"] == seed and meta["config"]["budget_arm"] == "L"
        t = pd.read_csv(src, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
        scores.append(rows.beatmap_id.map(t.score).to_numpy())
        hashes.append(digest)
    assert np.isfinite(scores).all()
    return np.mean(scores, axis=0), hashes


def choose(rows):
    seg, _, n, plays, total, _, _ = study.period_scores(rows, 5.0)
    rank = study.trim_order(rows)
    high = rows.loss.to_numpy(float) < study.b.f.bounds.CAP
    groups = [idx for idx in rows.groupby("player_id", sort=False).indices.values() if len(idx) > 1]
    parts = []
    for i, j in study.b.f.bounds.pair_blocks(groups):
        ok = ~(high[i] & high[j])
        parts.append(np.stack((i[ok], j[ok])).astype(np.int32))
    i, j = np.concatenate(parts, axis=1)
    del parts
    d = rows.score.to_numpy()
    ell = rows.loss.to_numpy(float)
    gap = d[i] - d[j]
    far = (np.abs(gap) >= 6) & (gap * (ell[i] - ell[j]) < 0)
    hard = np.bincount(seg[i[far]], minlength=len(n)) > 0
    drop = hard | (total / plays > 350)
    masks = dict(base=np.ones(len(rows), bool), only15=rank >= n[seg] * 15 // 100)
    for q in [0, 5, 10, 15]:
        masks[f"combo{q}"] = ~drop[seg] & (rank >= n[seg] * q // 100)
    return seg, i, j, masks, dict(hard=int(hard.sum()), combo=int(drop.sum()))


def comparison(a, b):
    """Paired resampling of whole base accounts. Percentage-point change in record-weighted rates."""
    rng = np.random.default_rng(20261220)
    out = []
    for _ in range(20):
        sample = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=100)
        x, y = sample @ a.reshape(len(a), -1), sample @ b.reshape(len(b), -1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(100 * (y[:, 1::2] / y[:, ::2] - x[:, 1::2] / x[:, ::2]))
    return dict(
        zip(BANDS, np.nanpercentile(np.concatenate(out), [2.5, 97.5], axis=0).T.tolist(), strict=True)
    )


def standardize(before, after):
    """Keep the pre-trimming distribution of gap bins on common support."""
    m0, r0 = before
    m1, r1 = after
    ok = (m0 > 0) & (m1 > 0)
    return dict(
        coverage=float(m0[ok].sum() / m0.sum()),
        initial=float(r0[ok].sum() / m0[ok].sum()),
        adjusted=float(np.average(r1[ok] / m1[ok], weights=m0[ok])),
    )


def analyze(part):
    orig, _, _, ha, _, _ = study.b.load(part)
    rows = orig[orig.loss.to_numpy(float) < np.log1p(-0.92)].reset_index(drop=True)
    alt, hashes = alternative(rows, part)
    seg, i, j, masks, counts = choose(rows)
    s = seg[i].astype(np.int32)
    acc = -np.expm1(rows.loss.to_numpy(float))
    d = rows.score.to_numpy()
    gap = d[i] - d[j]
    rev = gap * (acc[i] - acc[j]) > 0
    tie = (gap == 0) | (acc[i] == acc[j])
    bins = np.minimum(np.abs(gap), 6).astype(np.int8)
    fine = np.minimum(np.abs(gap) * 10, 60).astype(np.int8)
    del gap
    ag = alt[i] - alt[j]
    other = ag * (acc[i] - acc[j]) > 0
    across = (acc[i] >= 0.965) != (acc[j] >= 0.965)
    near = across & (acc[i] >= 0.955) & (acc[i] <= 0.975) & (acc[j] >= 0.955) & (acc[j] <= 0.975)
    top = (acc[i] > 0.995) | (acc[j] > 0.995)
    slices = [np.flatnonzero(bins == k).astype(np.int32) for k in range(7)]
    slices.extend(
        [
            np.flatnonzero((bins >= 3) & (bins < 6)),
            slice(None),
            np.flatnonzero(across),
            np.flatnonzero(near),
            np.flatnonzero(top),
            np.flatnonzero(np.abs(ag) >= 6),
            np.flatnonzero((np.abs(ag) >= 3) & (np.abs(ag) < 6)),
        ]
    )
    del ag
    cids = pd.factorize(rows.beatmap_id)[0]
    users = pd.factorize(rows.player_id_base)[0]
    nuser = users.max() + 1
    nchart = cids.max() + 1
    periods = seg.max() + 1
    ctrl = study.inventory(rows, seg, masks["base"])[1]
    arm = {}
    blocks = {}
    reference = {}
    out = dict(ha50=ha, L=hashes, marked=counts, arms=arm)
    for name, keep in masks.items():
        info, w = study.inventory(rows, seg, keep)
        arm[name] = info
        ok = keep[i] & keep[j]
        assert ok.sum() == info["pairs"] and (ok & across).sum() == info["dan"]
        n = np.bincount(seg[keep], minlength=periods)
        hc = np.bincount(seg[keep & (acc > 0.995)], minlength=periods)
        degree = np.where(acc > 0.995, n[seg] - hc[seg], n[seg] - 1)
        active = keep & (degree > 0)
        assert degree[active].sum() == 2 * info["pairs"]
        exposure = np.bincount(cids[active], weights=degree[active] * w[seg[active]], minlength=nchart)
        np.testing.assert_allclose(exposure.sum(), 2 * info["mass"])
        if name == "base":
            eligible = np.flatnonzero(exposure > 0)
            scores = np.zeros(nchart)
            scores[cids] = d
            quintiles = np.array_split(eligible[np.argsort(scores[eligible])], 5)
        info.update(
            accounts=int(np.unique(users[active]).size),
            charts=int((exposure > 0).sum()),
            active_records=int(active.sum()),
            quintiles=[
                dict(charts=len(q), lost=int((exposure[q] == 0).sum()), mass=float(exposure[q].sum()))
                for q in quintiles
            ],
        )
        info["bands"] = {}
        if name == "combo15":
            filtered = rows[keep].reset_index(drop=True)
            _, _, _, p, t, _, _ = study.period_scores(filtered, 5.0)
            info["above350_after_trim"] = int((t / p > 350).sum())
        data = blocks[name] = np.zeros((nuser, len(BANDS), 2))
        for col, (key, idx) in enumerate(zip(BANDS, slices, strict=True)):
            subset = idx[ok[idx]] if not isinstance(idx, slice) else np.flatnonzero(ok)
            segment = s[subset]
            weight = w[segment]
            r = (other if key.startswith("L") else rev)[subset]
            u = users[i[subset]]
            data[:, col, 0] = np.bincount(u, weights=weight, minlength=nuser)
            data[:, col, 1] = np.bincount(u, weights=weight * r, minlength=nuser)
            info["bands"][key] = dict(
                pairs=len(r),
                reversals=int(r.sum()),
                mass=float(weight.sum()),
                wr=float(weight[r].sum()),
                rate=float(np.average(r, weights=weight)),
                constant_rate=float(np.average(r, weights=ctrl[segment])),
                users=int(np.count_nonzero(data[:, col, 0])),
                reversing_users=int(np.count_nonzero(data[:, col, 1])),
            )
            if not key.startswith("L"):
                info["bands"][key]["ties"] = int(tie[subset].sum())
                if key in ("all", "3-6", "dan") and name in ("combo0", "combo15"):
                    m = np.bincount(fine[subset], weights=weight, minlength=61)
                    v = np.bincount(fine[subset], weights=weight * r, minlength=61)
                    if name == "combo0":
                        reference[key] = (m, v)
                    else:
                        info["bands"][key]["standardized"] = standardize(reference[key], (m, v))
        assert info["bands"]["6+"]["reversals"] == 0 or not name.startswith("combo")
        print(
            part,
            name,
            info["pairs"],
            info["charts"],
            [round(k["rate"] * 100, 3) for k in info["bands"].values()],
            flush=True,
        )
    ref = json.loads(study.b.f.OUT.read_text())[part]["sweep"]["high"]["92"]
    assert all(arm["base"][key] == ref[key] for key in ("pairs", "dan", "charts"))
    np.testing.assert_allclose(arm["base"]["bands"]["6+"]["rate"], ref["far"]["rate"])
    out["trim_delta95"] = comparison(blocks["combo0"], blocks["combo15"])
    return out


if __name__ == "__main__":
    OUT.write_text(json.dumps({p: analyze(p) for p in ("val", "train")}, indent=2, allow_nan=False) + "\n")
