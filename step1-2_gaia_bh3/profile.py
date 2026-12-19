#!/usr/bin/env python3
"""Profile-likelihood errors for P and e (astro-only and combined).

The local Hessian at the optimum turned out to give absurdly small errors for
the nonlinear parameters, so we measure the real width by profiling: at each
trial value of the parameter of interest we RE-OPTIMISE everything else
(the other two nonlinear params and the 9 linear ones by WLS).
"""
import sys
import numpy as np
from scipy.optimize import minimize
import bh3_fitter as B

import os  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'step3_dr4'))
from paths import BH3 as REPO  # noqa: E402
df, _ = B.load_astrometry(f'{REPO}/epochast.dat')
rv = B.load_rv(f'{REPO}/epochrv.dat')
Y = df.centroid_pos_al.values
W = 1.0 / df.centroid_pos_error_al.values**2
RVW = 1.0 / rv.radial_velocity_err.values**2


def chi2(P, e, M0, with_rv):
    pard, cov, c2, res, X, Yd = B.fit_astro_linear(df, P, e, M0)
    if with_rv:
        p = np.array([pard[k] for k in B.ASTRO_LIN])
        d = dict(zip(B.ASTRO_LIN, p))
        a1, inc, Om, w = B.elements_rv_branch(*B.ti_to_elements(d['A'], d['B'], d['F'], d['G']))
        a1_au = a1 / d['plx']
        K1 = 2*np.pi*a1_au*np.sin(inc)/((P/B.DAY_PER_YR)*np.sqrt(1-e*e))*B.AUYR_TO_KMS
        nu = B.true_anomaly(P, e, M0, rv.t_day.values)
        v = K1*(np.cos(w+nu) + e*np.cos(w))
        gam = np.sum(RVW*(rv.radial_velocity.values - v))/np.sum(RVW)
        c2 += float(np.sum(((rv.radial_velocity.values - gam - v))**2 * RVW))
    return c2


def profiled(param, values, e0, M00, with_rv, chi0flag):
    out = []
    warm = [float(e0), float(M00)]
    for v in values:
        if param == 'P':
            f = lambda t: chi2(v, abs(t[0]), t[1], with_rv)
        else:  # e
            f = lambda t: chi2(t[0], v, t[1], with_rv) if t[0] > 0 else 1e15
        r = minimize(f, warm, method='Nelder-Mead',
                     options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000, maxfev=4000))
        warm = list(r.x)
        out.append(r.fun)
        print(f"      {param}={v:<11.5g} chi2={r.fun:10.3f} dchi2={r.fun-chi0flag[0]:8.3f} "
              f"(e={abs(r.x[0]):.5f})", flush=True)
    return np.array(out)


def report(tag, param, values, chi2s, chi0):
    d = chi2s - chi0
    inside = values[d <= 1.0]
    if len(inside) == 0:
        print(f"  {tag} {param}: no crossing of dchi2=1 on this grid "
              f"(min dchi2 = {d.min():.2f})")
        return
    print(f"  {tag} {param}: dchi2=1 interval = [{inside.min():.4g}, {inside.max():.4g}]  "
          f"-> half-width ~ {(inside.max()-inside.min())/2:.4g}")
    for v, dd in zip(values, d):
        if dd < 6:
            print(f"        {param}={v:<12.4g} dchi2={dd:6.2f}")


print("=" * 74)
print("PROFILE-LIKELIHOOD ERRORS")
print("=" * 74)
P0, e0, M00 = 4235.860739, 0.728239, 5.926343
chi0_a = chi2(P0, e0, M00, False)
chi0_c = chi2(P0, e0, M00, True)
print(f"best chi2: astro-only={chi0_a:.3f}   combined={chi0_c:.3f}")

for tag, with_rv, c0 in (("ASTRO-ONLY", False, chi0_a), ("COMBINED", True, chi0_c)):
    print(f"\n--- {tag}")
    raw = list(np.arange(3300.0, 5400.0, 25.0)) + [P0]
    Pv = np.array(sorted(set(raw), key=lambda v: abs(v - P0)))
    ch = profiled('P', Pv, e0, M00, with_rv, [c0])
    report(tag, 'P', Pv, ch, c0)
    rawe = list(np.arange(0.60, e0, 0.005)) + [e0] + list(np.arange(e0 + 0.005, 0.86, 0.005))
    ev = np.array(sorted(set(rawe), key=lambda v: abs(v - e0)))
    ch2 = profiled('e', ev, e0, M00, with_rv, [c0])
    report(tag, 'e', ev, ch2, c0)
