"""Per-eclipse depth scale (template x s + local linear baseline, +-0.3 d window) for every eclipse in every sector,
pipeline LC and own TESScut LC. Tests depth constancy between sectors and the claimed missing eclipses in S98.
usage: per_ecl.py -> per_eclipse.csv, per_ecl.png"""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from common import hlsp, cut_lc
from ephem import model, trap
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = __file__.rsplit('/', 1)[0]
E = json.load(open(f'{HERE}/ephem.json'))
tpl = [E['template'][k] for k in ['d1', 'd2', 't14a', 't23a', 't14b', 't23b', 'phase2']]
P, T0 = E['P'], E['T0']
rows = []
for sec in [6, 71, 72, 98, 1751]:
    srcs = [('cut', cut_lc(sec))] + ([] if sec == 1751 else [('hlsp', hlsp(sec)[:2])])
    oc = {r['sector']: r['Tmin'] - (T0 + r['E'] * P) for r in E['sectors']}[sec]   # sector-mean timing offset
    for src, (t, y) in srcs:
        for n in np.arange(np.floor((t.min() - T0) / P * 2), np.ceil((t.max() - T0) / P * 2) + 1):
            tc = T0 + n * P / 2 + oc
            m = np.abs(t - tc) < 0.3
            if m.sum() < 20 or np.sum(np.abs(t[m] - tc) < 0.05) < 3 or np.sum(t[m] < tc - 0.12) < 3 or np.sum(t[m] > tc + 0.12) < 3:
                continue
            shape = 1 - model(t[m], tpl, P, T0, oc)          # positive dip profile, template depths
            A = np.vstack([np.ones(m.sum()), t[m] - tc, -shape]).T
            c, *_ = np.linalg.lstsq(A, y[m], rcond=None)
            r = y[m] - A @ c
            cv = np.linalg.inv(A.T @ A) * np.var(r)
            rows.append(dict(sector=sec, src=src, n_half=int(n), kind='prim' if n % 2 == 0 else 'sec', tc=tc,
                             scale=c[2] / c[0], e_scale=np.sqrt(cv[2, 2]) / c[0], rms=np.std(r / c[0])))
df = pd.DataFrame(rows)
df.to_csv(f'{HERE}/per_eclipse.csv', index=False, float_format='%.6g')
for (sec, src), g in df.groupby(['sector', 'src']):
    w = 1 / g.e_scale**2
    mu = np.sum(w * g.scale) / w.sum()
    chi = np.sum(w * (g.scale - mu)**2) / (len(g) - 1)
    print(f'S{sec:5d} {src:4s} n={len(g):3d} mean scale={mu:.3f}±{np.sqrt(1/w.sum())*np.sqrt(max(chi,1)):.3f}  median={g.scale.median():.3f}  '
          f'red.chi2={chi:.1f}  prim={g[g.kind=="prim"].scale.median():.3f} sec={g[g.kind=="sec"].scale.median():.3f}')
fig, ax = plt.subplots(5, 1, figsize=(14, 16))
for a, sec in zip(ax, [6, 71, 72, 98, 1751]):
    for src, c in [('cut', 'k'), ('hlsp', 'r')]:
        g = df[(df.sector == sec) & (df.src == src)]
        a.errorbar(g.tc, g.scale, g.e_scale, fmt='o', color=c, ms=3, label=src)
    a.axhline(1, color='b', lw=0.5); a.set_ylim(-0.5, 2); a.set_title(f'S{sec}: eclipse depth / S71-72 template'); a.legend()
plt.tight_layout(); plt.savefig(f'{HERE}/per_ecl.png', dpi=70)
