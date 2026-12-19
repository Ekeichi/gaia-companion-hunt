"""Chunked eclipse timing (~6.5-d chunks) vs LTTE; profile chi2 over A = M1/M2 with linear ephemeris free."""
import numpy as np, glob
exec(open('ltte.py').read().split('# refine P with sector shifts')[0])   # reuse loaders, orbit, template
P, T0 = 1.1857112, 3259.9956
tmpl = template(allt, allf, P, T0)
for k in ('S43', 'S45'):
    t, f = sectors[k]; ph = np.mod(t - T0, P) / P
    print(k, 'folded ppm (20 bins):', [int(np.median(f[(ph >= a) & (ph < a + 0.05)]) * 1e6) for a in np.arange(0, 1, 0.05)])
rows = []
for k, (t, f) in sectors.items():
    if k in ('S43', 'S45'):
        continue
    edges = np.arange(t.min(), t.max() + 6.5, 6.5)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t < b)
        if m.sum() < 100 or np.ptp(t[m]) < 3:
            continue
        tt, ff = t[m], f[m]
        dts = np.linspace(-0.02, 0.02, 801)
        chi = np.array([np.sum((ff - tmpl((tt - T0 - d) / P))**2) for d in dts])
        i = np.argmin(chi)
        sl = slice(max(0, i - 25), i + 26)
        A2, B2, _ = np.polyfit(dts[sl], chi[sl], 2)
        s2 = chi[i] / (len(ff) - 1)
        rows.append((k, np.median(tt), -B2 / (2 * A2), np.sqrt(s2 / A2) if A2 > 0 else 0.05))
tm = np.array([r[1] for r in rows]); dt = np.array([r[2] for r in rows]); er = np.array([r[3] for r in rows])
L = -z1_over_c(tm)
def fit(Afix, er):
    y = dt - Afix * L
    X = np.vstack([np.ones_like(tm), tm - T0]).T
    c, *_ = np.linalg.lstsq(X / er[:, None], y / er, rcond=None)
    return np.sum(((y - X @ c) / er)**2), c
# free A
X = np.vstack([np.ones_like(tm), tm - T0, L]).T
c, *_ = np.linalg.lstsq(X / er[:, None], dt / er, rcond=None)
chi = np.sum(((dt - X @ c) / er)**2); dof = len(tm) - 3
scale = np.sqrt(max(chi / dof, 1))
cov = np.linalg.inv((X / er[:, None]).T @ (X / er[:, None])) * scale**2
print(f'{len(tm)} chunks; free fit: A = M1/M2 = {c[2]:.3f} +- {np.sqrt(cov[2,2]):.3f} (errors x{scale:.2f} for chi2/dof={chi/dof:.2f})')
for Afix in (0, 0.4, 0.6, 0.83, 1.0, 1.3):
    print(f'  A fixed {Afix:4.2f}: chi2 = {fit(Afix, er*scale)[0]:7.1f}  (dof {len(tm)-2})')
print(f'{"chunk":6s} {"BTJD":>8s} {"O-C_lin(min)":>12s} {"err":>5s} {"LTTE A_fit":>10s} {"LTTE A=0.83":>11s}')
chi0, c0 = fit(c[2], er)
for (k, tt_, d, e_), l in zip(rows, L):
    print(f'{k:6s} {tt_:8.1f} {(d - c0[0] - c0[1]*(tt_-T0))*1440:+12.2f} {e_*1440*scale:5.2f} {c[2]*l*1440:+10.2f} {0.83*l*1440:+11.2f}')
fm = 0.6618
for q in (c[2] - np.sqrt(cov[2, 2]), c[2], c[2] + np.sqrt(cov[2, 2])):
    if q > 0:
        M2 = fm * (1 + q)**2
        print(f'   M1/M2={q:.3f} -> M2={M2:.2f}  M1={q*M2:.2f}')
