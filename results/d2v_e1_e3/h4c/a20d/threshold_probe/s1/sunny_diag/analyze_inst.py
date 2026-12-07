import json, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

ROOT = Path('/home/mikechu/Documents/Projects/DCR')
BASE = Path('/tmp/tp_diag')
z = np.load(BASE / 'h_sample.npz')
h, p, win, tok, chart, chart_ids = z['h'], z['p'], z['win'], z['tok'], z['chart'], z['chart_ids']
w = np.load(ROOT / 'results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/w_tp_d100_l0.001.npy').astype(np.float32)
d = h.astype(np.float32) @ w

recs = []
for cid in chart_ids:
    osu = ROOT / f'data/osu_cache/{int(cid)}.osu'
    if osu.exists():
        recs.append({'row_id': str(int(cid)), 'osu_path': str(osu)})
(BASE / 'graph_manifest.jsonl').write_text('\n'.join(json.dumps(r) for r in recs) + '\n')
proc = subprocess.run(['node', str(BASE / 'sunny_graph.mjs'), str(BASE / 'graph_manifest.jsonl'), str(ROOT)],
                      capture_output=True, text=True, cwd=ROOT)
if proc.returncode != 0:
    raise SystemExit(proc.stderr[-3000:])
graphs = {}
for line in proc.stdout.splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    if r.get('times') and r.get('values'):
        graphs[int(r['row_id'])] = (np.asarray(r['times'], float), np.asarray(r['values'], float), r.get('star'))
print('graphs ok', len(graphs), 'of', len(recs))

def threshold_np(dd, pp, delta=0.1):
    P = float(pp.sum())
    if P <= 0:
        return 0.0
    o = np.argsort(-dd, kind='stable')
    ds, ps = dd[o], pp[o]
    W, S = np.cumsum(ps), np.cumsum(ps * ds)
    cand = np.where(W > 0, (S - delta * P) / np.maximum(W, 1e-12), -np.inf)
    return float(cand.max())

n = len(d)
inst = np.full(n, np.nan); local = np.full(n, np.nan)
pref_mean = np.full(n, np.nan); pref_max = np.full(n, np.nan)
for i in range(n):
    c = int(chart[i])
    if c not in graphs:
        continue
    times, vals, _ = graphs[c]
    t = (int(win[i]) * 16 + int(tok[i]) * 0.02) * 1000.0
    inst[i] = np.interp(t, times, vals)
    t0, t1 = int(win[i]) * 16000.0, int(win[i]) * 16000.0 + 16000.0
    m = (times >= t0) & (times < t1)
    local[i] = vals[m].mean() if m.any() else np.interp((t0 + t1) / 2, times, vals)
    mp = times <= t1
    if mp.any():
        pref_mean[i] = vals[mp].mean()
        pref_max[i] = vals[mp].max()

tf = pd.DataFrame({'chart': chart.astype(int), 'win': win.astype(int), 'tok': tok.astype(int),
                   'd': d, 'p': p, 'inst': inst, 'local': local,
                   'pref_mean': pref_mean, 'pref_max': pref_max})

def agg(g):
    dd, pp = g.d.values, g.p.values
    return pd.Series({'mean_d': dd.mean(), 'notemean': (dd * pp).sum() / max(pp.sum(), 1e-9),
                      'x': threshold_np(dd, pp), 'local': g.local.iloc[0],
                      'pref_mean': g.pref_mean.iloc[0], 'pref_max': g.pref_max.iloc[0],
                      'inst_mean': g.inst.mean()})
dw = tf.groupby(['chart', 'win']).apply(agg).reset_index()
scores = pd.read_parquet(ROOT / 'results/unified/full_p4_s1/scores.parquet', columns=['beatmap_id', 'sunny'])
dw['chart_sunny'] = dw.chart.map(scores.set_index('beatmap_id')['sunny'])
print('windows', len(dw), 'charts', dw.chart.nunique())
print('inst quantiles', np.nanpercentile(tf.inst, [10, 50, 90]))
print('local quantiles', np.nanpercentile(dw.local, [10, 50, 90]))
print('pref_mean quantiles', np.nanpercentile(dw.pref_mean, [10, 50, 90]))
print('graph star vs scores sunny corr', spearmanr(
    [graphs[int(c)][2] for c in dw.chart.unique()],
    [scores.set_index('beatmap_id').loc[c, 'sunny'] for c in dw.chart.unique()]).statistic)

def corr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return (np.nan, np.nan, int(m.sum()))
    return (float(spearmanr(a[m], b[m]).statistic), float(pearsonr(a[m], b[m])[0]), int(m.sum()))

# token-level: map window values to tokens
tf = tf.merge(dw[['chart', 'win', 'x', 'notemean']], on=['chart', 'win'], how='left')
print('\n== token-level (Spearman, Pearson, N) ==')
for name, a, b in [('d vs instantaneous', tf.d, tf.inst),
                   ('d vs local16 mean', tf.d, tf.local),
                   ('d vs prefix mean', tf.d, tf.pref_mean),
                   ('d vs prefix max', tf.d, tf.pref_max),
                   ('d vs window x', tf.d, tf.x),
                   ('d vs window notemean', tf.d, tf.notemean)]:
    s, r, m = corr(a, b); print(f'{name:28s} {s:+.4f} {r:+.4f} N={m}')

# within-window: center both by window mean
tf['d_c'] = tf.d - tf.groupby(['chart', 'win']).d.transform('mean')
tf['inst_c'] = tf.inst - tf.groupby(['chart', 'win']).inst.transform('mean')
print('\n== within-window (Spearman, Pearson, N) ==')
for name, a, b in [('d_c vs inst_c', tf.d_c, tf.inst_c)]:
    s, r, m = corr(a, b); print(f'{name:28s} {s:+.4f} {r:+.4f} N={m}')

print('\n== window-level (Spearman, Pearson, N) ==')
for name, a, b in [('notemean vs local', dw.notemean, dw.local),
                   ('notemean vs prefix_mean', dw.notemean, dw.pref_mean),
                   ('notemean vs prefix_max', dw.notemean, dw.pref_max),
                   ('notemean vs x', dw.notemean, dw.x),
                   ('x vs local', dw.x, dw.local),
                   ('x vs prefix_mean', dw.x, dw.pref_mean),
                   ('local vs prefix_mean', dw.local, dw.pref_mean)]:
    s, r, m = corr(a, b); print(f'{name:28s} {s:+.4f} {r:+.4f} N={m}')

print('\n== per-chart (Spearman, Pearson, N) ==')
ch = dw.groupby('chart').agg(mean_d=('notemean', 'mean'), local=('local', 'mean'),
                             pref=('pref_mean', 'mean'), star=('chart_sunny', 'first')).reset_index()
for name, a, b in [('mean_d vs chart_sunny', ch.mean_d, ch.star),
                   ('mean local vs chart_sunny', ch.local, ch.star),
                   ('mean_d vs mean local', ch.mean_d, ch.local),
                   ('mean_d vs mean prefix', ch.mean_d, ch.pref)]:
    s, r, m = corr(a, b); print(f'{name:32s} {s:+.4f} {r:+.4f} N={m}')

print('\n== within-chart (Spearman, Pearson, N) ==')
dw['nm_c'] = dw.notemean - dw.groupby('chart').notemean.transform('mean')
dw['loc_c'] = dw.local - dw.groupby('chart').local.transform('mean')
dw['pref_c'] = dw.pref_mean - dw.groupby('chart').pref_mean.transform('mean')
for name, a, b in [('nm_c vs loc_c', dw.nm_c, dw.loc_c),
                   ('nm_c vs pref_c', dw.nm_c, dw.pref_c),
                   ('x vs loc_c', dw.x, dw.loc_c)]:
    s, r, m = corr(a, b); print(f'{name:28s} {s:+.4f} {r:+.4f} N={m}')

dw.to_parquet(BASE / 'window_inst_sunny.parquet', index=False)
print('\nsaved', BASE / 'window_inst_sunny.parquet')
