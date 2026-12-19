"""Skeptic audit of the LTTE claim. Uses dynamique/eclipse_times.csv (one pipeline per sector, as dynamique/ltte_fit.py).
Tests: (1) slopes-only information (free offset per sector), (2) offsets-only (per-sector means), (3) T_peri phase scan with A>0,
(4) block bootstrap by TESS orbit, (5) sign test A<0."""
import sys, json
import numpy as np, pandas as pd
from scipy.optimize import least_squares
sys.path.insert(0, '../dynamique')
from common import G, ltte_eb, rv1, C_KMS

BASE = {'S6': 'QLP_KSP', 'S71': 'SPOC_PDC', 'S72': 'SPOC_PDC', 'S98': 'OWN', 'S1751': 'SPOC_PDC'}
d = pd.read_csv('../dynamique/eclipse_times.csv')
d = d[[BASE.get(s) == p for s, p in zip(d.sector, d.pipeline)]]
med = d.groupby('kind').depth.transform('median')
d = d[(d.depth / med).between(0.6, 1.5) & (d.err < 3 / 1440) & ~((d.sector == 'S98') & (d.tmin < 3997))].reset_index(drop=True)
ph = np.where(d.kind == 'sec', 0.5, 0.0); E = d.n.values + ph; t = d.tmin.values
sec = (d.kind == 'sec').values; sectors = list(d.sector.unique())
orb0 = dict(P=G['P'], Tp=G['Tp'], e=G['e'], w=G['w'], K1=G['K1'])

def design(A_on, free_off, orb=orb0):
    """columns: T0 (or per-sector offsets), P, dsec, [A * -z1]"""
    cols = [np.ones_like(t)] if not free_off else [(d.sector == s).values.astype(float) for s in sectors]
    cols += [E, sec.astype(float)]
    if A_on: cols.append(ltte_eb(t, 1.0, **orb))
    return np.array(cols).T

def wls(X, err):
    W = 1 / err**2
    cov = np.linalg.inv(X.T @ (X * W[:, None])); p = cov @ (X.T @ (W * t))
    r = (t - X @ p) / err
    return p, np.sqrt(np.diag(cov)), float(r @ r)

# per-sector error inflation from the LTTE model (as dynamique does), but done here independently
err = d.err.values.copy()
for _ in range(3):
    p, _, _ = wls(design(True, False), err)
    r = (t - design(True, False) @ p) / err
    for s in sectors:
        m = (d.sector == s).values; err[m] *= max(1, np.sqrt(np.mean(r[m]**2)))
infl = {s: float(np.median(err[(d.sector == s).values] / d.err.values[(d.sector == s).values])) for s in sectors}
out = {'N': int(len(d)), 'inflation': infl}

for tag, A_on, free_off in [('lin', 0, 0), ('ltte', 1, 0), ('lin_freeoff', 0, 1), ('ltte_freeoff', 1, 1)]:
    p, e, c2 = wls(design(A_on, free_off), err)
    out[tag] = dict(chi2=round(c2, 1), dof=int(len(t) - len(p)), A=(round(p[-1], 3), round(e[-1], 3)) if A_on else None)
print(json.dumps(out, indent=1))

# (2) offsets only: per-sector weighted mean O-C (after the in-sector slope is set by the global P) -> 5 points
p, _, _ = wls(design(True, False), err)
res = t - design(True, False) @ p + p[-1] * ltte_eb(t, 1.0)          # data minus linear part
tab = []
for s in sectors:
    m = (d.sector == s).values; w = 1 / err[m]**2
    tab.append((s, float(np.mean(t[m])), float(np.sum(w * res[m]) / w.sum() * 1440), float(1440 / np.sqrt(w.sum())),
                float(np.mean(p[-1] * ltte_eb(t[m], 1.0)) * 1440)))
print('sector  <t>  O-C(min)  err  LTTE_model(min)'); [print('%-6s %8.1f %7.2f %5.2f %7.2f' % r) for r in tab]

# (3) phase scan of the Gaia orbit (T_peri shifted) with A free (any sign): where is the minimum, and what A?
scan = []
for dT in np.arange(-430, 431, 5.0):
    o = dict(orb0, Tp=G['Tp'] + dT)
    pp, ee, c2 = wls(design(True, False, o), err)
    scan.append((dT, c2, pp[-1]))
scan = np.array(scan)
i0 = np.argmin(scan[:, 1]); pos = scan[scan[:, 2] > 0]; neg = scan[scan[:, 2] < 0]
print('phase scan: global min dT=%.0f chi2=%.1f A=%.2f | best A>0: dT=%.0f chi2=%.1f A=%.2f | best A<0: dT=%.0f chi2=%.1f A=%.2f' % (
    *scan[i0], *pos[np.argmin(pos[:, 1])], *neg[np.argmin(neg[:, 1])]))
print('chi2 at dT=0: %.1f; fraction of phase shifts with chi2 < chi2(0)+9: %.2f' % (scan[scan[:, 0] == 0][0, 1], np.mean(scan[:, 1] < scan[scan[:, 0] == 0][0, 1] + 9)))

# (4) block bootstrap by TESS orbit (~13.7 d blocks) for A
blk = np.floor((t - t.min()) / 13.7).astype(int); ub = np.unique(blk)
rng = np.random.default_rng(1); As = []
for _ in range(2000):
    pick = rng.choice(ub, len(ub)); idx = np.concatenate([np.where(blk == b)[0] for b in pick])
    X = design(True, False)[idx]; W = 1 / err[idx]**2
    try:
        pp = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (W * t[idx])); As.append(pp[-1])
    except np.linalg.LinAlgError:
        pass
As = np.array(As)
print('block bootstrap (%d TESS orbits): A = %.3f, 16-84%% = %.3f-%.3f, 2.5-97.5%% = %.3f-%.3f' % (len(ub), np.median(As), *np.percentile(As, [16, 84, 2.5, 97.5])))
assert out['ltte']['chi2'] < out['lin']['chi2']

# (3b) phase scan restricted to physical A (0.3-2): how sharply does timing alone pin the Gaia phase?
phys = scan[(scan[:, 2] > 0.3) & (scan[:, 2] < 2.0)]
c0 = scan[scan[:, 0] == 0][0, 1]
ok = phys[phys[:, 1] < c0 + 9]
print('physical-A shifts within dchi2<9 of dT=0:', ok[:, 0].tolist())
print('dchi2 at selected shifts:', {int(r[0]): (round(r[1] - c0, 1), round(r[2], 2)) for r in scan if r[0] in (-200, -100, -60, -30, 30, 60, 100, 200, 400)})
