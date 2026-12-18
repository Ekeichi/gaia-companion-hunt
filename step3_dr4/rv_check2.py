#!/usr/bin/env python3
"""BH3 RVs: a PROPER RV-only fit (local optimiser, many starts), then compare
the RV-only period constraint with the astrometric one.

The first attempt used a coarse grid in Tp, which cannot resolve an e=0.73 RV
curve (sharply peaked).  chi2/dof came out 7.4 at best -- evidence the fit was
not converged, not evidence about the period.
"""
import sys
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')

rows = [[float(x) for x in l.split()]
        for l in open('/Users/antoine/gaia_bh3/epochrv.dat')
        if l.strip() and not l.startswith('#')]
A = np.array(rows)
jd, rv, rverr = A[:, 1], A[:, 2], A[:, 3]
REF = 2457936.875
t = (jd - REF) / 365.25

out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)


def model(Pd, K, e, w, Tp, gamma):
    Pm = Pd / 365.25
    M = np.mod(2 * np.pi / Pm * (t - Tp), 2 * np.pi)
    E = M.copy()
    for _ in range(80):
        d = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E = E - d
        if np.max(np.abs(d)) < 1e-13:
            break
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2),
                        np.sqrt(1 - e) * np.cos(E / 2))
    return gamma + K * (np.cos(nu + w) + e * np.cos(w))


def chi2(Pd, K, e, w, Tp, gamma):
    if not (0 <= e < 0.95) or K <= 0:
        return 1e12
    return float(np.sum(((rv - model(Pd, K, e, w, Tp, gamma)) / rverr) ** 2))


def fit_at(Pd, n_starts=24, seed=0):
    rng = np.random.default_rng(seed)
    best = (np.inf, None)
    for i in range(n_starts):
        x0 = [40 + 40 * rng.random(), 0.2 + 0.6 * rng.random(),
              2 * np.pi * rng.random(), Pd / 365.25 * rng.random(), -350]
        r = minimize(lambda x: chi2(Pd, *x), x0, method='Powell',
                     bounds=[(1, 300), (0.0, 0.94), (-4 * np.pi, 4 * np.pi),
                             (-Pd / 365.25, 2 * Pd / 365.25), (-450, -250)],
                     options=dict(maxiter=8000, xtol=1e-9, ftol=1e-9))
        if r.fun < best[0]:
            best = (float(r.fun), r.x)
    return best


P("=" * 92)
P("BH3 RADIAL VELOCITIES -- PROPER RV-ONLY FIT")
P("=" * 92)
P("")
P(f"  {len(t)} RVs over {jd.max()-jd.min():.0f} d = "
  f"{(jd.max()-jd.min())/365.25:.2f} yr")
P(f"  peak-to-peak {rv.max()-rv.min():.1f} km/s  ->  K ~ "
  f"{(rv.max()-rv.min())/2:.1f} km/s")
P("")
P(f"  {'P (d)':>10}{'chi2':>11}{'chi2/dof':>11}{'K':>9}{'e':>8}{'gamma':>10}")
grid = [1500, 2000, 2500, 3000, 3500, 4000, 4235.86, 4500, 5000, 6000, 8000]
res = []
for Pd in grid:
    c, x = fit_at(Pd, n_starts=24, seed=int(Pd) % 999)
    res.append((Pd, c, x))
    P(f"  {Pd:>10.1f}{c:>11.2f}{c/(len(t)-5):>11.3f}{x[0]:>9.2f}{x[1]:>8.3f}"
      f"{x[4]:>10.2f}")
P("")
k = int(np.argmin([r[1] for r in res]))
P(f"  RV-only best: P = {res[k][0]:.1f} d,  chi2/dof = "
  f"{res[k][1]/(len(t)-5):.3f},  K = {res[k][2][0]:.1f} km/s,  "
  f"e = {res[k][2][1]:.3f}")
P("")
P("  Published: P = 4235.86 d, e = 0.7282, K = 57.2 km/s")
P("")
P("  NOTE the RV span (4.9 yr) is 89 % of the astrometric baseline (5.5 yr),")
P("  so the RVs are NOT a short arc -- but they still cover only 42 % of the")
P("  orbit.  Their job in the notebook is to break the node ambiguity and fix")
P("  the mass function, not to pin the period.")
open('/Users/antoine/gaia_hunt/mine/rv_check2_report.txt', 'w').write("\n".join(out))
print("\nwritten: rv_check2_report.txt")
