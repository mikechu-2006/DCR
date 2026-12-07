import numpy as np, pandas as pd
root = "data/processed/h4c_a20d_token_states/val"
idx = pd.read_parquet(root + "/index.parquet")
h = np.memmap(root + "/h.bin", dtype=np.float16, mode="r").reshape(-1, 512)
p = idx.p_i.to_numpy(np.float32)
tok = idx.token_idx.to_numpy(np.int32)
win = idx.window_idx.to_numpy(np.int32)
bid = idx.beatmap_id.to_numpy(np.int64)
change = np.flatnonzero(np.r_[True, bid[1:] != bid[:-1]])
ptr = np.r_[change, len(bid)]
chart = np.repeat(np.arange(len(change)), np.diff(ptr))
maxwin = int(win.max()) + 1
key = chart.astype(np.int64) * maxwin + win
nb = len(change) * maxwin
den_c = np.bincount(chart, weights=p, minlength=len(change))
den_w = np.bincount(key, weights=p, minlength=nb)

def load_d(name):
    w = np.load("results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/" + name).astype(np.float32)
    d = np.empty(len(idx), np.float32)
    for a in range(0, len(idx), 500_000):
        b = min(len(idx), a + 500_000)
        d[a:b] = h[a:b].astype(np.float32) @ w
    return d

for tag, name in [("tp_d100", "w_tp_d100_l0.001.npy"), ("noteweight", "w_noteweight_l0.001.npy")]:
    d = load_d(name)
    nm = np.bincount(chart, weights=p * d, minlength=len(change)) / np.maximum(den_c, 1e-9)
    wm = np.bincount(key, weights=p * d, minlength=nb) / np.maximum(den_w, 1e-9)
    rc = d - nm[chart]
    rw = d - wm[key]
    print("=== " + tag + " ===")
    for a, b in [(0, 9), (10, 19), (20, 39), (40, 79), (360, 439), (720, 759), (760, 799)]:
        m = (tok >= a) & (tok <= b)
        pm = max(float(p[m].sum()), 1e-9)
        print("  tok %3d-%3d pm=%.3f  chartmean: mean=%+.3f abs=%.3f  winmean: mean=%+.3f abs=%.3f" % (
            a, b, p[m].sum() / p.sum(),
            float((p[m] * rc[m]).sum() / pm), float((p[m] * np.abs(rc[m])).sum() / pm),
            float((p[m] * rw[m]).sum() / pm), float((p[m] * np.abs(rw[m])).sum() / pm)))
    for cond, name2 in [((win == 0) & (tok < 20), "chart_start"), ((win >= 1) & (tok < 20), "interior_start"),
                        ((win >= 1) & (tok >= 360) & (tok < 440), "interior_mid")]:
        m = cond
        pm = max(float(p[m].sum()), 1e-9)
        print("  %-14s pm=%.3f chartmean mean=%+.3f abs=%.3f | winmean mean=%+.3f abs=%.3f" % (
            name2, p[m].sum() / p.sum(),
            float((p[m] * rc[m]).sum() / pm), float((p[m] * np.abs(rc[m])).sum() / pm),
            float((p[m] * rw[m]).sum() / pm), float((p[m] * np.abs(rw[m])).sum() / pm)))
