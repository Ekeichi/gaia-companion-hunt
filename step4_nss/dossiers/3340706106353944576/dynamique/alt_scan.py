"""Alternatives to the Gaia-LTTE reading of the O-C:
  (a) phase scan: Gaia orbit with T_peri shifted by dT (A free, any sign) -> does the timing alone find the Gaia phase?
  (b) period scan without Gaia: linear + eccentric LTTE with free P_mod, e, w, T, amplitude (multi-start) and a pure sinusoid;
  (c) jackknife: drop one sector at a time.
Writes alt_scan.json."""
import json
import numpy as np
from scipy.optimize import least_squares
from common import G, ltte_eb, z1_days
from ltte_fit import select, noise_scale, fit, model, P0, T00

d = select(); err = noise_scale(d)
y = d.tmin.values; x = d.n.values + d.ph.values; sec = (d.kind == 'sec').values.astype(float)
lin = np.vstack([np.ones_like(x), x, sec]).T


def chi2_lin_plus(sig):
    """Profile chi2 with the linear ephemeris (+ secondary offset) and a free amplitude for the signal shape sig."""
    X = np.c_[lin, sig] if sig is not None else lin
    c, *_ = np.linalg.lstsq(X / err[:, None], (y - T00 - P0 * x) / err, rcond=None)
    return np.sum(((y - T00 - P0 * x - X @ c) / err)**2), c


out = {}
chi_lin = chi2_lin_plus(None)[0]
chi_gaia, cg = chi2_lin_plus(-z1_days(y))
out['chi2_linear'], out['chi2_gaia_ltte'] = chi_lin, chi_gaia
# (a) phase scan
dts = np.linspace(-G['P'] / 2, G['P'] / 2, 857)
scan = np.array([chi2_lin_plus(-z1_days(y, Tp=G['Tp'] + dT))[0] for dT in dts])
amp = np.array([chi2_lin_plus(-z1_days(y, Tp=G['Tp'] + dT))[1][3] for dT in dts])
i = np.argmin(scan)
ok = scan < scan[i] + 1
out['phase_scan'] = dict(best_dT=float(dts[i]), dT_1sigma=[float(dts[ok].min()), float(dts[ok].max())], A_at_best=float(amp[i]),
                         chi2_best=float(scan[i]), chi2_at_0=float(chi_gaia), chi2_worst=float(scan.max()),
                         second_best_outside_50d=float(scan[np.abs(dts - dts[i]) > 50].min()))
print('(a) phase scan: best dT = %+.1f d (1-sigma %+.1f..%+.1f), A there %.3f; chi2 best %.1f, at Gaia phase %.1f, next minimum >50 d away %.1f, linear-only %.1f'
      % (dts[i], dts[ok].min(), dts[ok].max(), amp[i], scan[i], chi_gaia, out['phase_scan']['second_best_outside_50d'], chi_lin))

# (b) period scan without Gaia
rng = np.random.default_rng(0)
def ecc_ltte(q, P):
    amp_d, e, w, Tp = q
    return amp_d / (G['K1'] * G['P'] * np.sqrt(1 - G['e']**2) / (2 * np.pi * 299792.458)) * z1_days(y, P=P, Tp=Tp, e=e, w=w)
Ps = np.unique(np.r_[np.geomspace(150, 3000, 160), np.linspace(780, 940, 33)])
best_e, best_s = [], []
for P in Ps:
    # sinusoid: profile over phase with linear algebra
    s = np.sin(2 * np.pi * y / P); c = np.cos(2 * np.pi * y / P)
    X = np.c_[lin, s, c]
    cc, *_ = np.linalg.lstsq(X / err[:, None], (y - T00 - P0 * x) / err, rcond=None)
    best_s.append(np.sum(((y - T00 - P0 * x - X @ cc) / err)**2))
    # eccentric: multi-start nonlinear in (e, w, Tp), amplitude and linear terms profiled
    bc = np.inf
    for _ in range(12):
        q0 = [rng.uniform(0, 0.7), rng.uniform(0, 360), rng.uniform(0, P)]
        def r(q):
            e, w, Tp = q
            if not 0 <= e < 0.9:
                return np.full(len(y), 1e3)
            return (y - T00 - P0 * x - chi2_lin_plus(z1_days(y, P=P, Tp=Tp, e=e, w=w))[1] @ np.c_[lin, z1_days(y, P=P, Tp=Tp, e=e, w=w)].T) / err
        try:
            rr = least_squares(r, q0, bounds=([0, -720, -2 * P], [0.89, 720, 2 * P]))
            bc = min(bc, 2 * rr.cost)
        except Exception:
            pass
    best_e.append(bc)
best_e, best_s = np.array(best_e), np.array(best_s)
j, k = np.argmin(best_e), np.argmin(best_s)
alt = np.abs(np.log(Ps / Ps[j])) > 0.15
out['period_scan'] = dict(ecc_best_P=float(Ps[j]), ecc_best_chi2=float(best_e[j]), ecc_best_chi2_outside_15pct=float(best_e[alt].min()),
                          ecc_P_of_that=float(Ps[alt][np.argmin(best_e[alt])]), sin_best_P=float(Ps[k]), sin_best_chi2=float(best_s[k]),
                          grid=[[float(a), float(b), float(c)] for a, b, c in zip(Ps, best_e, best_s)])
print('(b) free eccentric LTTE: best P_mod = %.0f d (chi2 %.1f; 3 more nonlinear + 1 amplitude parameters than Gaia-fixed %.1f); best outside +-15%%: P = %.0f d chi2 %.1f'
      % (Ps[j], best_e[j], chi_gaia, out['period_scan']['ecc_P_of_that'], out['period_scan']['ecc_best_chi2_outside_15pct']))
print('    pure sinusoid: best P_mod = %.0f d chi2 %.1f' % (Ps[k], best_s[k]))

# (c) jackknife
jk = {}
for s_ in d.sector.unique():
    m = (d.sector != s_).values
    p, e, c2, dof = fit(d[m].reset_index(drop=True), 'ltte', err[m])
    jk[s_] = (float(p[3]), float(e[3]), float(c2), int(dof))
out['jackknife_drop_sector'] = jk
print('(c) jackknife A = M1/M2 when dropping:', {k: f'{v[0]:.3f}+-{v[1]:.3f}' for k, v in jk.items()})
json.dump(out, open('alt_scan.json', 'w'), indent=1)

# (d) in-sector O-C slopes = radial velocity of the EB relative to the mean (LTTE derivative), vs Gaia RV curve of the giant
from common import rv1, C_KMS
pl = fit(d, 'ltte', err)[0]
res_lin = y - (pl[0] + pl[1] * x + pl[2] * sec)            # O-C w.r.t. the LTTE-fit ephemeris, LTTE left in
rows = []
for grp in (('S6',), ('S71', 'S72'), ('S98',)):
    m = d.sector.isin(grp).values
    X = np.vstack([np.ones(m.sum()), y[m] - y[m].mean()]).T
    W = 1 / err[m]
    c, *_ = np.linalg.lstsq(X * W[:, None], res_lin[m] * W, rcond=None)
    cov = np.linalg.inv((X * W[:, None]).T @ (X * W[:, None]))
    tt = np.linspace(y[m].min(), y[m].max(), 200)
    pred = -pl[3] * (rv1(tt) - G['gamma']).mean()        # EB velocity relative to the triple's centre of mass, km/s
    rows.append(('+'.join(grp), float(c[1] * C_KMS), float(np.sqrt(cov[1, 1]) * C_KMS), float(pred)))
out['sector_slopes_kms'] = rows
print('(d) O-C slope per sector as velocity (km/s; measured, error, predicted -A*(v1-gamma)):', [(r[0], round(r[1], 1), round(r[2], 1), round(r[3], 1)) for r in rows])
json.dump(out, open('alt_scan.json', 'w'), indent=1)
