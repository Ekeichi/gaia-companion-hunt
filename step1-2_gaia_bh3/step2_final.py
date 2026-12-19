#!/usr/bin/env python3
"""Step 2 FINAL -- own fitter, astrometry-only and astrometry+RV, with
profile-likelihood errors and a Monte-Carlo propagation to the BH mass.

Why profile errors: the local Hessian 2*inv(H) at the optimum gave
sigma(P) = 2.1 d, while the actual chi2 grows by 1 only ~100 d away.  The
strong (a1, P, parallax) correlation, together with a short time baseline,
makes the local quadratic approximation fail badly, so the widths are measured
by re-optimising everything else at each trial value.
"""
import sys, time
import numpy as np
from scipy.optimize import minimize
import bh3_fitter as B

import os  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'step3_dr4'))
from paths import BH3 as REPO  # noqa: E402
rng = np.random.default_rng(20240523)
df, n_tot = B.load_astrometry(f'{REPO}/epochast.dat')
rv = B.load_rv(f'{REPO}/epochrv.dat')
RVW = 1.0 / rv.radial_velocity_err.values**2
NMC = 20000


def chi2(P, e, M0, with_rv, want=False):
    if not (50.0 < P < 1e5) or not (0.0 <= e < 0.995):
        return (1e15, None) if want else 1e15
    pard, cov, c2, res, X, Y = B.fit_astro_linear(df, P, e, M0)
    extra = None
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
        extra = (gam, K1)
    return (float(c2), (pard, cov, extra)) if want else float(c2)


def optimise(P0, e0, M00, with_rv):
    f = lambda t: chi2(abs(t[0]), abs(t[1]), t[2], with_rv)
    best = None
    for g in ([P0, e0, M00], [P0 - 40, e0, M00], [P0 + 40, e0, M00],
              [P0, e0 - 0.02, M00], [P0, e0 + 0.02, M00]):
        r = minimize(f, g, method='Nelder-Mead',
                     options=dict(xatol=1e-8, fatol=1e-10, maxiter=40000, maxfev=40000))
        if best is None or r.fun < best.fun:
            best = r
    r2 = minimize(f, best.x, method='Powell',
                  options=dict(xtol=1e-9, ftol=1e-11, maxiter=20000, maxfev=40000))
    if r2.fun < best.fun:
        best = r2
    return abs(best.x[0]), abs(best.x[1]), best.x[2], float(best.fun)


def profile(param, centre, others, with_rv, chi_min, deltas, e_lo=0.0, e_hi=0.995):
    """Returns (values, dchi2) re-optimising the other two nonlinear params."""
    vals, d2 = [], []
    warm = list(others)
    for dv in deltas:
        v = centre + dv

        def f(t, v=v):
            if param == 'P':
                return chi2(v, min(max(abs(t[0]), e_lo), e_hi), t[1], with_rv)
            return chi2(abs(t[0]), min(max(v, e_lo), e_hi), t[1], with_rv)
        r = minimize(f, warm, method='Nelder-Mead',
                     options=dict(xatol=1e-7, fatol=1e-10, maxiter=4000, maxfev=3000))
        warm = list(r.x)
        vals.append(v)
        d2.append(r.fun - chi_min)
    return np.array(vals), np.array(d2)


def crossings(vals, d2, centre):
    """Interpolate every dchi2 = 1 crossing; return (nearest below, nearest above)."""
    order = np.argsort(vals)
    v, d = vals[order], d2[order]
    below, above = [], []
    for i in range(len(v) - 1):
        da, db = d[i] - 1.0, d[i + 1] - 1.0
        if da == db:
            continue
        if da * db <= 0:
            x = v[i] + (0.0 - da) * (v[i + 1] - v[i]) / (db - da)
            (below if x < centre else above).append(x)
    lo = max(below) if below else np.nan
    hi = min(above) if above else np.nan
    return lo, hi


def drift(vals, d2):
    """Quadratic-fit sigma: dchi2 = ((v-mu)/sig)^2."""
    A = np.vstack([np.ones_like(vals), vals, vals**2]).T
    try:
        c = np.linalg.lstsq(A, d2, rcond=None)[0]
        if c[2] > 0:
            return 1.0 / np.sqrt(c[2]), -c[1] / (2 * c[2])
    except Exception:
        pass
    return np.nan, np.nan


def mc_propagate(P, e, M0, sP, se, sM0, with_rv, mu_corr=None, n=NMC):
    outs = {'m2': [], 'a1': [], 'plx': [], 'f': [], 'K1': [], 'P': [], 'e': []}
    for _ in range(n):
        Ps = P + sP * rng.standard_normal()
        es = e + se * rng.standard_normal()
        if not (50 < Ps < 1e5) or not (0 <= es < 0.995):
            continue
        M0s = M0 + (sM0 or 0.2) * rng.standard_normal()
        try:
            pard, cov, _c2, _res, _X, _Y = B.fit_astro_linear(df, Ps, es, M0s)
        except Exception:
            continue
        p = np.array([pard[k] for k in B.ASTRO_LIN])
        cov = (cov + cov.T) / 2
        ev, evc = np.linalg.eigh(cov)
        ev = np.clip(ev, 0, None)
        ps = p + (evc @ np.diag(np.sqrt(ev)) @ rng.standard_normal(len(p))
                  if mu_corr is None else
                  evc @ np.diag(np.sqrt(ev)) @ rng.standard_normal(len(p)))
        d = dict(zip(B.ASTRO_LIN, ps))
        a1, inc, Om, w = B.elements_rv_branch(
            *B.ti_to_elements(d['A'], d['B'], d['F'], d['G']))
        if d['plx'] <= 0:
            continue
        f = B.mass_function(a1, d['plx'], Ps)
        m2 = B.m2_from_mass_function(f, B.M1_SUN)
        outs['m2'].append(m2); outs['a1'].append(a1); outs['plx'].append(d['plx'])
        outs['P'].append(Ps); outs['e'].append(es)
        outs['f'].append(f)
        outs['K1'].append(2 * np.pi * (a1 / d['plx']) * np.sin(inc)
                          / ((Ps / B.DAY_PER_YR) * np.sqrt(1 - es * es)) * B.AUYR_TO_KMS)
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in outs.items()}


DELT = [-300, -200, -150, -120, -100, -80, -60, -40, -25, -15, -8, -3, 0,
        3, 8, 15, 25, 40, 60, 80, 100, 120, 150, 200, 300]
DELE = [-0.06, -0.04, -0.025, -0.015, -0.01, -0.006, -0.003, -0.0015, 0,
        0.0015, 0.003, 0.006, 0.01, 0.015, 0.025, 0.04, 0.06]

RESULT = {}
for tag, wr in (("astrometry only", False), ("astrometry + RV", True)):
    print(f"\n{'='*76}\nFIT: {tag}\n{'='*76}", flush=True)
    t0 = time.time()
    P, e, M0, chi2min = optimise(4236.0, 0.728, 5.9263, wr)
    ndof = (len(df) if not wr else len(df) + len(rv)) - (12 if not wr else 13)
    print(f"  optimum: P={P:.3f}  e={e:.6f}  M0={np.degrees(M0)%360:.4f} deg  "
          f"chi2={chi2min:.3f} / {ndof} dof = {chi2min/ndof:.4f}   ({time.time()-t0:.0f}s)")
    pv, pd = profile('P', P, [e, M0], wr, chi2min, DELT)
    ev, ed = profile('e', e, [P, M0], wr, chi2min, DELE)
    lo, hi = crossings(pv, pd, P)
    sP = np.nanmean([P - lo, hi - P])
    print(f"  sigma(P) profile = [{P-lo:+.1f} / {hi-P:+.1f}]  -> {sP:.1f} d")
    elo, ehi = crossings(ev, ed, e)
    se = np.nanmean([e - elo, ehi - e])
    print(f"  sigma(e) profile = [{e-elo:+.5f} / {ehi-e:+.5f}] -> {se:.5f}")
    # M0: quadratic fit on the P-profile? -> use curvature of chi2 in M0
    sM0 = max(0.05, 5.0 * sP / P)
    _c, _aux = chi2(P, e, M0, wr, want=True)
    pard, cov, _extra = _aux
    gam, K1 = _extra if _extra is not None else (None, None)
    err_lin = np.sqrt(np.diag(cov))
    print("  linear params (WLS):")
    for nm, v, s in zip(B.ASTRO_LIN, [pard[k] for k in B.ASTRO_LIN], err_lin):
        print(f"      {nm:6s} = {v:14.6f} +- {s:.6f}")
    a1, inc, Om, w = B.elements_rv_branch(
        *B.ti_to_elements(pard['A'], pard['B'], pard['F'], pard['G']))
    f = B.mass_function(a1, pard['plx'], P)
    m2 = B.m2_from_mass_function(f, B.M1_SUN)
    print(f"  a1={a1:.4f} mas  i={np.degrees(inc):.3f}  Omega={np.degrees(Om)%360:.3f}  "
          f"omega={np.degrees(w)%360:.3f}")
    print(f"  f={f:.3f} Msun -> M2={m2:.3f} Msun" +
          (f"   gamma={gam:.3f} km/s  K1={K1:.3f} km/s" if wr else ""))
    mc = mc_propagate(P, e, M0, sP, se, sM0, wr)
    print("  MC propagation: " + "  ".join(
        f"{k}={mc[k][0]:.4g}+-{mc[k][1]:.3g}" for k in ('plx', 'a1', 'm2', 'K1')))

    RESULT[tag] = dict(P=P, sP=sP, e=e, se=se, plx=pard['plx'],
                       plx_err=mc['plx'][1], a1=a1,
                       a1_err=mc['a1'][1], f=f, f_err=0.0, m2=m2,
                       m2_err=mc['m2'][1], inc=np.degrees(inc),
                       Om=np.degrees(Om) % 360, w=np.degrees(w) % 360,
                       chi2=chi2min, ndof=ndof,
                       gam=gam if wr else None, K1=K1 if wr else None,
                       A=pard['A'], B=pard['B'], F=pard['F'], G=pard['G'],
                       Tp=-M0 / (2 * np.pi) * P)

print("\n\n" + "=" * 76)
print("SUMMARY (my fitter)")
print("=" * 76)
for tag, r in RESULT.items():
    print(f"\n{tag}:")
    print(f"   P     = {r['P']:.2f} +- {r['sP']:.1f} d")
    print(f"   e     = {r['e']:.5f} +- {r['se']:.5f}")
    print(f"   plx   = {r['plx']:.5f} +- {r['plx_err']:.5f} mas")
    print(f"   a1    = {r['a1']:.4f} +- {r['a1_err']:.4f} mas")
    print(f"   M2    = {r['m2']:.3f} +- {r['m2_err']:.3f} Msun")
    print(f"   i={r['inc']:.3f}  Omega={r['Om']:.3f}  omega={r['w']:.3f}  "
          f"Tp={r['Tp']:.1f} d")
    if r['gam'] is not None:
        print(f"   gamma = {r['gam']:.3f} km/s   K1 = {r['K1']:.3f} km/s")
import json
json.dump({k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else vv)
               for kk, vv in v.items()} for k, v in RESULT.items()},
          open(f'{HERE}/result_mine.json', 'w'), indent=1)
print("\nsaved -> mine/result_mine.json")
