#!/usr/bin/env python3
"""Step 2a -- astrometry-only fit with my own WLS + grid search."""
import sys, time
import numpy as np
from scipy.optimize import minimize
import bh3_fitter as B

np.set_printoptions(precision=6, suppress=False)

# ------------------------------------------------------------------ data
import os  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'step3_dr4'))
from paths import BH3 as REPO  # noqa: E402
df, n_tot = B.load_astrometry(f'{REPO}/epochast.dat')
print(f"epochast.dat : {n_tot} rows -> {len(df)} after dropping outlier_flag==1")
print(f"time span    : {df.t_yr.min():.3f} .. {df.t_yr.max():.3f} yr  "
      f"({df.t_day.max()-df.t_day.min():.1f} d)")
print(f"median sigma : {np.median(df.centroid_pos_error_al):.4f} mas")

# ------------------------------------------------------------------ single star
# single-star = the 5-param subset (no orbit): use first 5 columns only
D5 = B.astro_design(df, np.zeros(len(df)), np.zeros(len(df)))[:, :5]
p5, c5, chi2_5, res5 = B.wls(D5, df.centroid_pos_al.values,
                            df.centroid_pos_error_al.values)
print(f"\n--- single-star (5 params) fit: chi2 = {chi2_5:.1f} "
      f"for {len(df)-5} dof  (chi2_red = {chi2_5/(len(df)-5):.2f})")
for n, v, s in zip(['ra*', 'dec', 'plx', 'mu_ra*', 'mu_dec'],
                   p5, np.sqrt(np.diag(c5))):
    print(f"    {n:8s} = {v:12.5f} +- {s:.5f}")
print(f"    rms residual = {np.std(res5):.3f} mas")

# ------------------------------------------------------------------ grid search
print("\n--- coarse grid over (P, e, M0) with 9 linear params solved by WLS")
t0 = time.time()
Pgrid = np.logspace(np.log10(400), np.log10(20000), 320)
egrid = np.array([0.0, 0.2, 0.35, 0.5, 0.6, 0.68, 0.75, 0.82, 0.88])
M0grid = np.linspace(0, 2 * np.pi, 12, endpoint=False)
best = []
for P in Pgrid:
    for e in egrid:
        for M0 in M0grid:
            try:
                _, _, chi2, *_ = B.fit_astro_linear(df, P, e, M0)
            except Exception:
                chi2 = np.inf
            best.append((chi2, P, e, M0))
best.sort(key=lambda x: x[0])
print(f"    {len(best)} evaluations in {time.time()-t0:.1f} s")
print("    top 8 coarse candidates:")
for chi2, P, e, M0 in best[:8]:
    print(f"      chi2={chi2:9.3f}  P={P:9.2f} d  e={e:.3f}  M0={np.degrees(M0)%360:7.2f} deg")

# ------------------------------------------------------------------ refinement
def chi2_of(theta):
    P, e, M0 = theta
    if not (50 < P < 1e5) or not (0 <= e < 0.995):
        return 1e12
    try:
        return B.fit_astro_linear(df, P, e, M0)[2]
    except Exception:
        return 1e12

results = []
for chi2, P, e, M0 in best[:6]:
    r = minimize(chi2_of, [P, e, M0], method='Nelder-Mead',
                 options=dict(xatol=1e-6, fatol=1e-8, maxiter=20000, maxfev=20000))
    results.append((float(r.fun), r.x[0], r.x[1], r.x[2]))
results.sort(key=lambda x: x[0])
print("\n--- after Nelder-Mead refinement (best 4 distinct):")
seen = []
for chi2, P, e, M0 in results:
    if any(abs(P - p) / p < 0.02 for p in seen):
        continue
    seen.append(P)
    print(f"      chi2={chi2:9.3f}  P={P:9.2f} d  e={e:.4f}  M0={np.degrees(M0)%360:7.2f} deg")
    if len(seen) >= 4:
        break

chi2_best, P_b, e_b, M0_b = results[0]
pard, cov, chi2_b, res, X, Y = B.fit_astro_linear(df, P_b, e_b, M0_b)
par = np.array([pard[k] for k in B.ASTRO_LIN])
ndof = len(df) - 9
print(f"\n=== BEST astrometry-only solution")
print(f"  P     = {P_b:.2f} d      chi2 = {chi2_b:.2f} / {ndof} dof  "
      f"(chi2_red = {chi2_b/ndof:.3f})")
print(f"  e     = {e_b:.4f}")
print(f"  M0    = {np.degrees(M0_b)%360:.3f} deg")
tp_days = -M0_b / (2 * np.pi) * P_b
print(f"  Tp    = {tp_days:.2f} d from J2017.5 (MJD {2457204.5 + tp_days:.2f})")
err = np.sqrt(np.diag(cov))
for n, v, s in zip(B.ASTRO_LIN, par, err):
    print(f"    {n:8s} = {v:12.5f} +- {s:.5f}")

pd_ = dict(zip(B.ASTRO_LIN, par))
A, Bt, F, G = pd_['A'], pd_['B'], pd_['F'], pd_['G']
a1, inc, Om, w = B.ti_to_elements(A, Bt, F, G)
print(f"  Thiele-Innes A={A:.5f} B={Bt:.5f} F={F:.5f} G={G:.5f}")
print(f"  -> a1 = {a1:.4f} mas | i = {np.degrees(inc):.3f} deg | "
      f"Omega = {np.degrees(Om)%360:.3f} deg | omega = {np.degrees(w)%360:.3f} deg")
f = B.mass_function(a1, par[2], P_b)
m2 = B.m2_from_mass_function(f, B.M1_SUN)
print(f"  -> mass function = {f:.2f} Msun ; M2 = {m2:.2f} Msun")

np.save(f'{HERE}/astro_best.npy',
        np.array([P_b, e_b, M0_b, chi2_b]))
print(f"\nTOTAL time {time.time()-t0:.1f} s")
