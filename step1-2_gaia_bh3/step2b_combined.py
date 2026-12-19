#!/usr/bin/env python3
"""Step 2b -- add radial velocities; joint astrometry+RV fit; uncertainties.

Strategy
--------
For a fixed nonlinear triplet (P, e, M0) the 9 astrometric parameters
(5 astrometric + 4 Thiele-Innes) are solved by weighted least squares, and the
RV semi-amplitude is *derived* from the Thiele-Innes elements (no extra
freedom except the systemic velocity gamma, which is linear).  So the outer
search is again over (P, e, M0); the covariance is then the full Hessian of
the total chi2 with respect to ALL parameters at the optimum, cov = 2 H^-1.
Derived masses get their errors from a Monte-Carlo over that covariance.
"""
import sys, time
import numpy as np
from scipy.optimize import minimize

import bh3_fitter as B

import os  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'step3_dr4'))
from paths import BH3 as REPO  # noqa: E402
NMC = 20000
rng = np.random.default_rng(12345)

df, n_tot = B.load_astrometry(f'{REPO}/epochast.dat')
rv = B.load_rv(f'{REPO}/epochrv.dat')
print(f"astro: {len(df)} pts | RV: {len(rv)} pts "
      f"(MJD {rv.obs_time_tcb.min():.0f}..{rv.obs_time_tcb.max():.0f})")
print(f"RV range: {rv.radial_velocity.min():.1f} .. {rv.radial_velocity.max():.1f} km/s "
      f"(span {rv.radial_velocity.max()-rv.radial_velocity.min():.1f})")

Y_ASTRO = df.centroid_pos_al.values
SIG_ASTRO = df.centroid_pos_error_al.values
W_ASTRO = 1.0 / SIG_ASTRO**2


# --------------------------------------------------------------- total chi2
def astro_model_matrix(P, e, M0):
    X, Y = B.orbit_xy(P, e, M0, df.t_day.values)
    return B.astro_design(df, X, Y)


def rv_curve(P, e, M0, p_lin):
    """Primary RV from the Thiele-Innes elements (km/s).  Returns v_orb, K1, elements."""
    d = dict(zip(B.ASTRO_LIN, p_lin))
    a1, inc, Om, w = B.elements_rv_branch(*B.ti_to_elements(d['A'], d['B'], d['F'], d['G']))
    a1_au = a1 / d['plx']
    P_yr = P / B.DAY_PER_YR
    K1 = 2 * np.pi * a1_au * np.sin(inc) / (P_yr * np.sqrt(1 - e * e)) * B.AUYR_TO_KMS
    nu = B.true_anomaly(P, e, M0, rv.t_day.values)
    v = K1 * (np.cos(w + nu) + e * np.cos(w))
    return v, K1, (a1, inc, Om, w)


def chi2_total(theta, with_rv):
    P, e, M0 = theta[0], theta[1], theta[2]
    p_lin = theta[3:12]
    if not (50 < P < 1e5) or not (0 <= e < 0.995):
        return 1e15
    try:
        D = astro_model_matrix(P, e, M0)
        res = Y_ASTRO - D @ p_lin
        chi2 = float(np.sum(res**2 * W_ASTRO))
        if with_rv:
            gam = theta[12]
            v_orb, K1, _ = rv_curve(P, e, M0, p_lin)
            r = rv.radial_velocity.values - gam - v_orb
            chi2 += float(np.sum((r / rv.radial_velocity_err.values) ** 2))
        return chi2
    except Exception:
        return 1e15


def nested_solve(P, e, M0, with_rv):
    """Solve linear params (WLS) + gamma for given (P,e,M0); return full theta, chi2."""
    pard, cov, chi2_a, res, X, Y = B.fit_astro_linear(df, P, e, M0)
    p_lin = np.array([pard[k] for k in B.ASTRO_LIN])
    theta = np.concatenate([[P, e, M0], p_lin])
    if with_rv:
        v_orb, K1, _ = rv_curve(P, e, M0, p_lin)
        y = rv.radial_velocity.values - v_orb
        wgt = 1.0 / rv.radial_velocity_err.values**2
        gam = float(np.sum(wgt * y) / np.sum(wgt))
        theta = np.concatenate([theta, [gam]])
    return theta, chi2_total(theta, with_rv)


def optimise(P0, e0, M00, with_rv):
    def obj(t):
        if not (50 < t[0] < 1e5) or not (0 <= t[1] < 0.995):
            return 1e15
        return nested_solve(t[0], t[1], t[2], with_rv)[1]
    r = minimize(obj, [P0, e0, M00], method='Nelder-Mead',
                 options=dict(xatol=1e-7, fatol=1e-9, maxiter=40000, maxfev=40000))
    return nested_solve(r.x[0], r.x[1], r.x[2], with_rv)


# --------------------------------------------------------------- covariance
def full_covariance(theta, with_rv, h=1e-5):
    """cov = 2 * inv(Hessian of chi2), central differences."""
    n = len(theta)
    chi0 = chi2_total(theta, with_rv)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            hi = h * max(abs(theta[i]), 1.0)
            hj = h * max(abs(theta[j]), 1.0)
            tp = theta.copy(); tp[i] += hi; tp[j] += hj
            tm = theta.copy(); tm[i] -= hi; tm[j] -= hj
            pp, mm = tp.copy(), tm.copy()
            if i == j:
                tp[i] = theta[i] + hi; tm[i] = theta[i] - hi
                hh = (chi2_total(tp, with_rv) - 2 * chi0 + chi2_total(tm, with_rv))
            else:
                fp = chi2_total(tp, with_rv); fm = chi2_total(tm, with_rv)
                ap = theta.copy(); ap[i] += hi; ap[j] -= hj
                am = theta.copy(); am[i] -= hi; am[j] += hj
                hh = (fp - fm - chi2_total(ap, with_rv) + chi2_total(am, with_rv))
            H[i, j] = H[j, i] = hh / (hi * hj)
    try:
        cov = 2.0 * np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = 2.0 * np.linalg.pinv(H)
    return cov, np.sqrt(np.abs(np.diag(cov)))


def derive(theta):
    P, e, M0 = theta[0], theta[1], theta[2]
    d = dict(zip(B.ASTRO_LIN, theta[3:12]))
    a1, inc, Om, w = B.elements_rv_branch(*B.ti_to_elements(d['A'], d['B'], d['F'], d['G']))
    f = B.mass_function(a1, d['plx'], P)
    m2 = B.m2_from_mass_function(f, B.M1_SUN)
    a1_au = a1 / d['plx']
    P_yr = P / B.DAY_PER_YR
    K1 = 2 * np.pi * a1_au * np.sin(inc) / (P_yr * np.sqrt(1 - e * e)) * B.AUYR_TO_KMS
    return dict(P=P, e=e, M0=np.degrees(M0) % 360, Tp=-M0 / (2 * np.pi) * P,
                a1=a1, inc=np.degrees(inc), Omega=np.degrees(Om) % 360,
                omega=np.degrees(w) % 360, plx=d['plx'], ra=d['ra'], dec=d['dec'],
                mura=d['mura'], mudec=d['mudec'], A=d['A'], B=d['B'], F=d['F'],
                G=d['G'], f=f, m2=m2, a1_au=a1_au, K1=K1)


def mc_errors(theta, cov, n=NMC):
    cov = np.asarray(cov, float)
    cov = (cov + cov.T) / 2.0
    ev, evc = np.linalg.eigh(cov)
    ev = np.clip(ev, 0.0, None)
    L = evc @ np.diag(np.sqrt(ev))
    samples = theta + rng.standard_normal((n, len(theta))) @ L.T
    keys = ['P', 'e', 'a1', 'inc', 'Omega', 'omega', 'plx', 'f', 'm2', 'K1', 'Tp']
    acc = {k: [] for k in keys}
    ok = 0
    for s in samples:
        if not (50 < s[0] < 1e5) or not (0 <= s[1] < 0.995):
            continue
        try:
            dd = derive(s)
        except Exception:
            continue
        for k in keys:
            acc[k].append(dd[k])
        ok += 1
    return {k: (np.mean(v), np.std(v)) for k, v in acc.items()}, ok


# =============================================================== ASTRO ONLY
print("\n" + "=" * 74)
print("ASTROMETRY ONLY")
print("=" * 74)
t0 = time.time()
best = np.load(f'{HERE}/astro_best.npy')
theta_a, chi2_a = optimise(best[0], best[1], best[2], with_rv=False)
cov_a, err_a = full_covariance(theta_a, with_rv=False)
n_a = len(df)
ndof_a = n_a - len(theta_a)
print(f"chi2 = {chi2_a:.2f} / {ndof_a} dof  = {chi2_a/ndof_a:.3f}   "
      f"(noise scaling sqrt(chi2/ndof) = {np.sqrt(chi2_a/ndof_a):.4f})")
da = derive(theta_a)
names_a = ['P', 'e', 'M0', 'ra', 'dec', 'plx', 'mura', 'mudec', 'B', 'A', 'G', 'F']
for i, nm in enumerate(names_a):
    print(f"   {nm:6s} = {theta_a[i]:14.6f} +- {err_a[i]:.6f}")
print(f"   Tp     = {da['Tp']:.2f} d from J2017.5 (MJD {2457204.5+da['Tp']:.2f})")
print(f"   a1 = {da['a1']:.4f} mas | i = {da['inc']:.3f} | Omega = {da['Omega']:.3f} "
      f"| omega = {da['omega']:.3f}")
print(f"   K1 (predicted) = {da['K1']:.2f} km/s")
print(f"   mass function f = {da['f']:.3f} Msun  ->  M2 = {da['m2']:.3f} Msun")
mca, oka = mc_errors(theta_a, cov_a)
print("   MC (astro-only): " + "  ".join(
    f"{k}={mca[k][0]:.4g}+-{mca[k][1]:.3g}" for k in ['P', 'e', 'plx', 'a1', 'm2']))

# =============================================================== COMBINED
print("\n" + "=" * 74)
print("ASTROMETRY + RADIAL VELOCITY")
print("=" * 74)
theta_c, chi2_c = optimise(theta_a[0], theta_a[1], theta_a[2], with_rv=True)
cov_c, err_c = full_covariance(theta_c, with_rv=True)
ndof_c = n_a + len(rv) - len(theta_c)
print(f"chi2 = {chi2_c:.2f} / {ndof_c} dof = {chi2_c/ndof_c:.3f}")
da_c = derive(theta_c)
gam = theta_c[12]
gam_err = err_c[12]
rv_orb, K1c, _ = rv_curve(theta_c[0], theta_c[1], theta_c[2], theta_c[3:12])
rr = rv.radial_velocity.values - gam - rv_orb
print(f"   gamma  = {gam:.3f} +- {gam_err:.3f} km/s")
print(f"   RV rms = {np.std(rr):.3f} km/s   "
      f"(median err {np.median(rv.radial_velocity_err):.3f})")
print(f"   chi2_RV = {np.sum((rr/rv.radial_velocity_err.values)**2):.2f} "
      f"for {len(rv)-4} dof")
names_c = names_a + ['gamma']
for i, nm in enumerate(names_c):
    print(f"   {nm:6s} = {theta_c[i]:14.6f} +- {err_c[i]:.6f}")
print(f"   Tp     = {da_c['Tp']:.2f} d from J2017.5 (MJD {2457204.5+da_c['Tp']:.2f})")
print(f"   a1 = {da_c['a1']:.4f} mas | i = {da_c['inc']:.3f} | Omega = {da_c['Omega']:.3f} "
      f"| omega = {da_c['omega']:.3f}")
print(f"   K1 = {K1c:.3f} km/s")
print(f"   mass function f = {da_c['f']:.3f} Msun  ->  M2 = {da_c['m2']:.3f} Msun")
mcc, okc = mc_errors(theta_c, cov_c)
print("   MC (combined): " + "  ".join(
    f"{k}={mcc[k][0]:.4g}+-{mcc[k][1]:.3g}" for k in ['P', 'e', 'plx', 'a1', 'm2']))

np.save(f'{HERE}/theta_astro.npy', theta_a)
np.save(f'{HERE}/cov_astro.npy', cov_a)
np.save(f'{HERE}/theta_comb.npy', theta_c)
np.save(f'{HERE}/cov_comb.npy', cov_c)
print(f"\ntotal time {time.time()-t0:.1f} s")
