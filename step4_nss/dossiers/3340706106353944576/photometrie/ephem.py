"""Linear ephemeris of the 1.186-d eclipses from all TESS sectors (needed to fold the Gaia epochs).
Template = two trapezoids fitted jointly on S71+S72 SPOC; per sector a free time shift + depth scale; then T(E) = T0 + P*E.
usage: ephem.py -> prints, writes ephem.json"""
import json, sys, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from common import hlsp, cut_lc, flatten, fold

HERE = __file__.rsplit('/', 1)[0]
P0, T00 = 1.185714, 3236.0278


def trap(ph, dep, t14, t23):
    x = np.abs(ph); ing = max((t14 - t23) / 2, 1e-5)
    return dep * np.clip((t14 / 2 - x) / ing, 0, 1)


def model(t, p, P, T0, dt=0.0, s=1.0):
    d1, d2, t14a, t23a, t14b, t23b, ph2 = p
    ph = fold(t - dt, T0, P)
    phs = ((t - dt - T0) / P - ph2 + 0.5) % 1 - 0.5
    return 1 - s * (trap(ph, d1, t14a, t23a) + trap(phs, d2, t14b, t23b))


def load(sec, src='hlsp'):
    t, y = (hlsp(sec)[:2] if src == 'hlsp' else cut_lc(sec))
    msk = np.abs(fold(t, T00, P0 / 2)) < 0.12
    f, _ = flatten(t, y, 0.6, mask=msk)
    ok = np.isfinite(f)
    t, f = t[ok], f[ok]
    s = 1.4826 * np.median(np.abs(f - np.median(f)))
    ok = np.abs(f - 1) < 0.02
    return t[ok], f[ok]


def per_eclipse(t, y, tpl, P, T0):
    """free time shift + depth scale + linear baseline for each eclipse (raw LC, +-0.3 d); returns array (tc, dt, err, scale)."""
    out = []
    for n in np.arange(np.ceil((t.min() - T0) / (P / 2)), np.floor((t.max() - T0) / (P / 2)) + 1):
        tc = T0 + n * P / 2; m = np.abs(t - tc) < 0.3
        if m.sum() < 10 or np.sum(np.abs(t[m] - tc) < 0.06) < 2 or np.sum(t[m] < tc - 0.15) < 2 or np.sum(t[m] > tc + 0.15) < 2:
            continue
        r = least_squares(lambda q: (q[0] + q[1] * (t[m] - tc)) * model(t[m], tpl, P, T0, q[2], q[3]) - y[m], [1, 0, 0, 1])
        c = np.linalg.inv(r.jac.T @ r.jac) * np.mean(r.fun**2)
        if abs(r.x[2]) < 0.05 and r.x[3] > 0.5:          # drop non-detections (e.g. the S98 missing eclipses) and runaway fits
            out.append((tc, r.x[2], np.sqrt(c[2, 2]), r.x[3]))
    return np.array(out)


if __name__ == '__main__':
    data = {71: load(71), 72: load(72)}
    t = np.concatenate([data[71][0], data[72][0]]); f = np.concatenate([data[71][1], data[72][1]])
    p0 = [0.007, 0.004, 0.11, 0.015, 0.115, 0.015, 0.5]
    r = least_squares(lambda p: model(t, p, P0, T00) - f, p0, bounds=([0, 0, .03, 0, .03, 0, .45], [.03, .03, .25, .2, .25, .2, .55]))
    tpl = r.x
    J = r.jac; cov = np.linalg.inv(J.T @ J) * np.mean(r.fun**2)
    print('template S71+72 SPOC: d1=%.0f d2=%.0f ppm  T14a=%.2f h T23a=%.2f h  T14b=%.2f h T23b=%.2f h  phase2=%.5f±%.5f' %
          (tpl[0]*1e6, tpl[1]*1e6, tpl[2]*P0*24, min(tpl[3], tpl[2])*P0*24, tpl[4]*P0*24, min(tpl[5], tpl[4])*P0*24, tpl[6], np.sqrt(cov[6, 6])))
    print('   errors: d1 %.0f d2 %.0f ppm' % (np.sqrt(cov[0, 0])*1e6, np.sqrt(cov[1, 1])*1e6))
    rows = []
    for sec in [6, 71, 72, 98, 1751]:
        # homogeneous own photometry (TESScut r=2.5 px) for every sector; sector time = weighted mean of per-eclipse shifts
        o = per_eclipse(*cut_lc(sec), tpl, P0, T00)
        w = 1 / o[:, 2]**2; mu = np.sum(w * o[:, 1]) / w.sum(); rc = np.sum(w * (o[:, 1] - mu)**2) / (len(o) - 1)
        E = np.round((np.median(o[:, 0]) - T00) / P0)
        rows.append(dict(sector=sec, n_ecl=len(o), E=int(E), Tmin=float(T00 + E * P0 + mu), err=float(np.sqrt(max(rc, 1) / w.sum())),
                         red_chi2=float(rc), depth_scale=float(np.median(o[:, 3]))))
    E = np.array([r_['E'] for r_ in rows]); T = np.array([r_['Tmin'] for r_ in rows]); e = np.array([r_['err'] for r_ in rows])
    w = 1 / e**2
    A = np.vstack([np.ones_like(E), E]).T
    cv = np.linalg.inv(A.T @ (A * w[:, None])); sol = cv @ A.T @ (w * T)
    oc = T - A @ sol
    chi2 = np.sum(oc**2 * w)
    sc = max(1, np.sqrt(chi2 / (len(T) - 2)))
    print(f'linear ephemeris: T0 = {sol[0]:.5f} ± {np.sqrt(cv[0,0])*sc:.5f} BTJD, P = {sol[1]:.7f} ± {np.sqrt(cv[1,1])*sc:.7f} d (chi2={chi2:.1f}, {len(T)-2} dof, errors x{sc:.1f})')
    for r_, o in zip(rows, oc):
        r_['O_C_min'] = float(o * 1440)
        print(f"  S{r_['sector']:5d} E={r_['E']:5d} Tmin={r_['Tmin']:.5f}±{r_['err']*1440:.2f} min  O-C={o*1440:+6.2f} min  n={r_['n_ecl']} red.chi2={r_['red_chi2']:.1f} depth scale (median)={r_['depth_scale']:.3f}")
    json.dump(dict(template=dict(zip(['d1', 'd2', 't14a', 't23a', 't14b', 't23b', 'phase2'], map(float, tpl))), T0=float(sol[0]), P=float(sol[1]),
                   eT0=float(np.sqrt(cv[0, 0]) * sc), eP=float(np.sqrt(cv[1, 1]) * sc), sectors=rows), open(f'{HERE}/ephem.json', 'w'), indent=1)
