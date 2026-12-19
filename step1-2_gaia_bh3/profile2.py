#!/usr/bin/env python3
"""Profile-likelihood widths for P and e (astro-only and combined).

For each trial value of the profiled parameter we re-optimise everything else:
the other nonlinear parameters by Nelder-Mead (warm-started) and the 9 linear
parameters by exact WLS.  The reported error is the delta-chi2 = 1 half-width.
"""
import sys, time
import numpy as np
from scipy.optimize import minimize
import bh3_fitter as B

import os  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'step3_dr4'))
from paths import BH3 as REPO  # noqa: E402
df, _ = B.load_astrometry(f'{REPO}/epochast.dat')
rv = B.load_rv(f'{REPO}/epochrv.dat')
RVW = 1.0 / rv.radial_velocity_err.values**2
P0, e0, M00 = 4235.860739, 0.728239, 5.926343


def chi2(P, e, M0, with_rv):
    if not (50 < P < 1e5) or not (0.0 <= e < 0.995):
        return 1e15
    pard, cov, c2, res, X, Yd = B.fit_astro_linear(df, P, e, M0)
    if with_rv:
        p = np.array([pard[k] for k in B.ASTRO_LIN])
        d = dict(zip(B.ASTRO_LIN, p))
        a1, inc, Om, w = B.elements_rv_branch(
            *B.ti_to_elements(d['A'], d['B'], d['F'], d['G']))
        a1_au = a1 / d['plx']
        K1 = (2 * np.pi * a1_au * np.sin(inc)
              / ((P / B.DAY_PER_YR) * np.sqrt(1 - e * e)) * B.AUYR_TO_KMS)
        nu = B.true_anomaly(P, e, M0, rv.t_day.values)
        v = K1 * (np.cos(w + nu) + e * np.cos(w))
        gam = np.sum(RVW * (rv.radial_velocity.values - v)) / np.sum(RVW)
        c2 += float(np.sum((rv.radial_velocity.values - gam - v) ** 2 * RVW))
    return c2


def profiled(param, values, with_rv, chi0):
    out = []
    warm = [e0, M00] if param == 'P' else [P0, M00]
    for v in values:
        if param == 'P':
            f = lambda t: chi2(v, abs(t[0]), t[1], with_rv)
            warm = [warm[0], warm[1]]
        else:
            f = lambda t: chi2(t[0], v, t[1], with_rv)
            warm = [warm[0], warm[1]]
        r = minimize(f, warm, method='Nelder-Mead',
                     options=dict(xatol=1e-6, fatol=1e-9, maxiter=3000, maxfev=2500))
        warm = [abs(r.x[0]), r.x[1]] if param == 'P' else [abs(r.x[0]), r.x[1]]
        out.append(r.fun)
        print(f"    {param}={v:<12.5g} chi2={r.fun:10.3f}  dchi2={r.fun-chi0:9.3f}",
              flush=True)
    return np.array(out)


def summary(tag, param, values, chis, chi0):
    chi0 = float(np.min(chis))
    print(f"     [profile minimum chi2 = {chi0:.4f}; value at reference = "
          f"{chis[values.index(min(values, key=lambda v: abs(v-(P0 if param=='P' else e0))))]:.4f}]")
    d = chis - chi0
    good = [v for v, dd in zip(values, d) if dd <= 1.0]
    if good:
        print(f"  ==> {tag} {param}: dchi2=1 inside [{min(good):.6g}, {max(good):.6g}]"
              f"  half-width ~ {(max(good)-min(good))/2:.6g}")
    else:
        print(f"  ==> {tag} {param}: NO crossing (min dchi2 = {d.min():.3f} "
              f"at {values[int(np.argmin(d))]:.5g})")


PGRID = [P0 + x for x in (-400, -200, -100, -60, -40, -25, -15, -10, -7, -5, -3,
                          -2, -1, 0, 1, 2, 3, 5, 7, 10, 15, 25, 40, 60, 100, 200, 400)]
EGRID = [e0 + x for x in (-0.15, -0.08, -0.04, -0.02, -0.01, -0.005, -0.002,
                          -0.001, -0.0005, 0.0, 0.0005, 0.001, 0.002, 0.005,
                          0.01, 0.02, 0.04, 0.08, 0.15)]

t0 = time.time()
for tag, wr in (("ASTRO-ONLY", False), ("COMBINED", True)):
    c0 = chi2(P0, e0, M00, wr)
    print(f"\n{'='*72}\n{tag}: best chi2 = {c0:.4f}\n{'='*72}", flush=True)
    print(" profile in P:", flush=True)
    ch = profiled('P', PGRID, wr, c0); summary(tag, 'P', PGRID, ch, c0)
    print(" profile in e:", flush=True)
    ch2 = profiled('e', EGRID, wr, c0); summary(tag, 'e', EGRID, ch2, c0)
print(f"\ntotal {time.time()-t0:.1f} s")
