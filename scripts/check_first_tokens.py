import numpy as np, pandas as pd
root = "data/processed/h4c_a20d_token_states/val"
idx = pd.read_parquet(root + "/index.parquet")
h = np.memmap(root + "/h.bin", dtype=np.float16, mode="r").reshape(-1, 512)
w = np.load("results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/w_tp_d100_l0.001.npy").astype(np.float32)
d = np.empty(len(idx), np.float32)
for a in range(0, len(idx), 500_000):
    b = min(len(idx), a + 500_000)
    d[a:b] = h[a:b].astype(np.float32) @ w
p = idx.p_i.to_numpy(np.float32)
tok = idx.token_idx.to_numpy(np.int32)
win = idx.window_idx.to_numpy(np.int32)
bid = idx.beatmap_id.to_numpy(np.int64)
change = np.flatnonzero(np.r_[True, bid[1:] != bid[:-1]])
ptr = np.r_[change, len(bid)]
chart = np.repeat(np.arange(len(change)), np.diff(ptr))
num = np.bincount(chart, weights=p * d, minlength=len(change))
den = np.bincount(chart, weights=p, minlength=len(change))
nm = num / np.maximum(den, 1e-9)
res = d - nm[chart]
gmean = float((p * d).sum() / p.sum())
print("tokens", len(idx), "charts", len(change), "global_mean_d", round(gmean, 4))
print("p_mass_by_token_position (share of all notes):")
for a, b in [(0, 9), (10, 19), (20, 39), (40, 79), (360, 439), (720, 759), (760, 799)]:
    m = (tok >= a) & (tok <= b)
    pm = float(p[m].sum())
    r = float((p[m] * res[m]).sum() / max(pm, 1e-9))
    ar = float((p[m] * np.abs(res[m])).sum() / max(pm, 1e-9))
    print("  tok %3d-%3d  n=%7d  pmass=%.3f  mean(d-chartmean)=%+.4f  mean|d-chartmean|=%.4f" % (a, b, int(m.sum()), pm / p.sum(), r, ar))
print("interior vs first window, first 20 tokens:")
for cond, name in [((win == 0) & (tok < 20), "chart_start(win0)"),
                   ((win >= 1) & (tok < 20), "interior(win>=1)"),
                   ((win >= 1) & (tok >= 360) & (tok < 440), "interior_middle")]:
    m = cond
    pm = float(p[m].sum())
    r = float((p[m] * res[m]).sum() / max(pm, 1e-9))
    ar = float((p[m] * np.abs(res[m])).sum() / max(pm, 1e-9))
    print("  %-22s n=%7d pmass=%.3f mean=%+.4f abs=%.4f" % (name, int(m.sum()), pm / p.sum(), r, ar))
print("first 20 tokens: distance to chart mean vs to global mean")
m = tok < 20
pm = float(p[m].sum())
print("  mean|d-chartmean|=%.4f  mean|d-globalmean|=%.4f" % (
    float((p[m] * np.abs(res[m])).sum() / max(pm, 1e-9)),
    float((p[m] * np.abs(d[m] - gmean)).sum() / max(pm, 1e-9))))
