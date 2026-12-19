#!/usr/bin/env python3
"""Final comparison table: my own fitter vs the ESA notebook (Step 1).

Errors:
  * P, e            : profile likelihood (dchi2 = 1), everything else re-fitted
  * plx, a1, i, Om, w : delta method on the exact WLS covariance of the
                     9 linear parameters (they are linear, so this is exact)
  * M2              : delta method on M2(a1, P, plx) with the above sigmas
"""
import sys, json, math
import numpy as np
import bh3_fitter as B

import os  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'step3_dr4'))
from paths import BH3 as REPO  # noqa: E402
df, _ = B.load_astrometry(f'{REPO}/epochast.dat')

RES = {'astro': dict(P=4235.860739, e=0.728239, sP=108.7, se=0.00511, M0=5.926343),
       'comb':  dict(P=4204.535109, e=0.726695, sP=83.7,  se=0.00392, M0=5.923848)}

NB = {
 'astro': dict(P=(4236.0, 109.0), e=(0.72824, 0.00528), plx=(1.68081, 0.00894),
               a1=(27.304, 0.544), a1sini=(15.207, 0.0), i=(110.589, 0.101),
               Om=(136.217, 0.140), w=(77.852, 0.162), M2=(33.34, 0.0)),
 'comb':  dict(P=(4210.6, 86.0), e=(0.72701, 0.00426), plx=(1.68358, 0.00774),
               a1=(27.17, 0.0), a1sini=(15.106, 0.238), i=(110.6142, 0.0892),
               Om=(136.191, 0.121), w=(77.814, 0.152), M2=(33.10, 2.0)),
}


def elements_from(pard):
    return B.elements_rv_branch(
        *B.ti_to_elements(pard['A'], pard['B'], pard['F'], pard['G']))


def angles(A, Bv, F, G):
    _, ii, oo, ww = B.ti_to_elements(A, Bv, F, G)
    return np.degrees(np.array([ii, oo % (2 * np.pi), ww % (2 * np.pi)]))


def delta(fn, pard, cov, names, keys, out_dim):
    idx = {n: i for i, n in enumerate(names)}
    p0 = np.array([pard[k] for k in names])
    J = []
    for k in keys:
        h = 1e-6 * max(abs(pard[k]), 1.0)
        vp, vm = p0.copy(), p0.copy()
        vp[idx[k]] += h; vm[idx[k]] -= h
        pp = dict(zip(names, vp)); mm = dict(zip(names, vm))
        J.append((np.atleast_1d(fn(pp)) - np.atleast_1d(fn(mm))) / (2 * h))
    J = np.array(J)                                  # (nkeys, out_dim)
    Cov = np.array([[cov[idx[i], idx[j]] for j in keys] for i in keys])
    V = J.T @ Cov @ J
    val = np.atleast_1d(fn(pard))
    return val, np.sqrt(np.abs(np.diag(V)))


rows = {}
for tag, th in RES.items():
    P, e, M0 = th['P'], th['e'], th['M0']
    pard, cov, chi2, res, X, Y = B.fit_astro_linear(df, P, e, M0)
    names = B.ASTRO_LIN
    keys = ['A', 'B', 'F', 'G', 'plx']
    a1v, a1e = delta(lambda d: elements_from(d)[0], pard, cov, names, keys, 1)
    angv, ange = delta(lambda d: angles(d['A'], d['B'], d['F'], d['G']),
                       pard, cov, names, ['A', 'B', 'F', 'G'], 3)
    s_plx = math.sqrt(cov[names.index('plx'), names.index('plx')])
    a1, s_a1, plx = float(a1v[0]), float(a1e[0]), pard['plx']
    m2 = B.m2_from_mass_function(B.mass_function(a1, plx, P), B.M1_SUN)

    def M2of(a, Pv, pl):
        return B.m2_from_mass_function(B.mass_function(a, pl, Pv), B.M1_SUN)
    d_a1 = (M2of(a1 + 1e-4, P, plx) - M2of(a1 - 1e-4, P, plx)) / 2e-4
    d_P = (M2of(a1, P + 1e-2, plx) - M2of(a1, P - 1e-2, plx)) / 2e-2
    d_pl = (M2of(a1, P, plx + 1e-6) - M2of(a1, P, plx - 1e-6)) / 2e-6
    s_M2 = math.sqrt((d_a1 * s_a1) ** 2 + (d_P * th['sP']) ** 2 + (d_pl * s_plx) ** 2)
    sini = math.sin(float(angv[0]) * math.pi / 180.0)
    a1sini = a1 * sini / plx          # AU
    s_a1sini = math.sqrt((sini / plx * s_a1) ** 2
                         + (a1 * sini / plx**2 * s_plx) ** 2)
    rows[tag] = dict(P=P, sP=th['sP'], e=e, se=th['se'], plx=plx, s_plx=s_plx,
                     a1=a1, s_a1=s_a1, a1sini=a1sini, s_a1sini=s_a1sini,
                     M2=float(m2), s_M2=s_M2,
                     inc=float(angv[0]), s_inc=float(ange[0]),
                     Om=float(angv[1]), s_Om=float(ange[1]),
                     w=float(angv[2]), s_w=float(ange[2]), chi2=float(chi2),
                     dm2=dict(a1=float(d_a1), P=float(d_P), plx=float(d_pl)))

for tag in ('astro', 'comb'):
    r, nb = rows[tag], NB[tag]
    print("\n" + "=" * 88)
    print(("ASTROMETRY ONLY" if tag == 'astro'
           else "ASTROMETRY + RADIAL VELOCITIES")
          + "     (pull = |mine - notebook| / notebook sigma)")
    print("=" * 88)
    print("%-24s %23s   %23s %8s" % ("quantity", "MY FITTER", "STEP 1 (notebook)", "pull"))
    print("-" * 88)

    def row(lab, mv, ms, nv, ns, fmt="{:.4f}"):
        mine = fmt.format(mv) + ((" +- " + fmt.format(ms)) if ms is not None else "")
        nbs = fmt.format(nv) + ((" +- " + fmt.format(ns)) if ns else "")
        pull = ("%7.2f s" % (abs(mv - nv) / ns)) if ns else "       -"
        print("%-24s %23s   %23s %8s" % (lab, mine, nbs, pull))

    row("P [days]", r['P'], r['sP'], nb['P'][0], nb['P'][1], "{:.2f}")
    row("eccentricity e", r['e'], r['se'], nb['e'][0], nb['e'][1], "{:.5f}")
    row("parallax [mas]", r['plx'], r['s_plx'], nb['plx'][0], nb['plx'][1], "{:.5f}")
    row("a1 [mas]", r['a1'], r['s_a1'], nb['a1'][0], nb['a1'][1], "{:.3f}")
    row("inclination i [deg]", r['inc'], r['s_inc'], nb['i'][0], nb['i'][1], "{:.3f}")
    mine_Om = r['Om'] - 180.0 if abs(r['Om'] - nb['Om'][0]) > 90 else r['Om']
    mine_w = r['w'] - 180.0 if abs(r['w'] - nb['w'][0]) > 90 else r['w']
    row("Omega [deg]", mine_Om, r['s_Om'], nb['Om'][0], nb['Om'][1], "{:.3f}")
    row("omega [deg]", mine_w, r['s_w'], nb['w'][0], nb['w'][1], "{:.3f}")
    row("a1*sin(i) [AU]", r['a1sini'], r['s_a1sini'], nb['a1sini'][0],
        nb['a1sini'][1], "{:.3f}")
    row("companion mass M2 [Msun]", r['M2'], r['s_M2'], nb['M2'][0],
        nb['M2'][1] or 0, "{:.2f}")
    print("   chi2 = %.2f   |  dM2/d(a1)=%.3f  dM2/dP=%.5f  dM2/dplx=%.2f"
          % (r['chi2'], r['dm2']['a1'], r['dm2']['P'], r['dm2']['plx']))

json.dump(rows, open(f'{HERE}/table.json', 'w'), indent=1, default=float)
print("\nsaved -> mine/table.json")
