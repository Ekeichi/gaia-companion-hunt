#!/usr/bin/env python3
"""Empirical: what n_coarse in M0 does the search actually need?

Fixes P at BH3's published value and e at the published value, then runs the
SAME refine_m0 used by the search with increasing n_coarse, and reports the
chi2/dof reached and the M0 found.
"""
import sys
import numpy as np
sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H
import reallib as L
import search2 as S

d = L.load_source(4318465066420528000)
t, psi, pfac, y, sig = d['t'], d['psi'], d['pfac'], d['al'], d['sig']
w = 1.0 / sig**2
dof = len(t) - 9
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

P("=" * 96)
P("M0 SCAN DENSITY ACTUALLY REQUIRED  (BH3, P and e fixed at published values)")
P("=" * 96)
P("")
P(f"  {'P (d)':>10}{'e':>8}{'n_coarse':>10}{'n_gold':>8}{'chi2/dof':>11}"
  f"{'M0 found':>11}{'evals':>8}")
for Pd, e in ((4235.86, 0.7282), (4235.86, 0.4), (4235.86, 0.9)):
    Pm = Pd / 365.25
    # reference: brute force with a huge scan
    M = np.linspace(0, 2*np.pi, 20001, endpoint=False)
    cs = np.empty(len(M))
    for i, m in enumerate(M):
        cs[i] = H.wls_chi2(
            H.full_columns(t, psi, pfac, Pm, e, m), y, w)[0]
    cbrute = cs.min()
    P(f"  {Pd:>10.2f}{e:>8.4f}{'brute':>10}{'20001':>8}{cbrute/dof:>11.3f}"
      f"{M[int(np.argmin(cs))]:>11.4f}{20001:>8}")
    for nc, ng in ((16, 14), (64, 14), (256, 14), (1024, 14)):
        c, M0, p, n = S.refine_m0(Pm, e, t, psi, pfac, y, w,
                                  n_coarse=nc, n_gold=ng)
        P(f"  {Pd:>10.2f}{e:>8.4f}{nc:>10}{ng:>8}{c/dof:>11.3f}"
          f"{M0:>11.4f}{n:>8}")

P("")
P("  'brute' is a 20001-point scan: the reachable floor for this (P, e).")
P("  If a given n_coarse misses that floor, the scan is too coarse for that e.")
P("  This is the quantitative version of Claude's point that the coarse grid")
P("  'underrates the true peak' at high eccentricity.")

open('/Users/antoine/gaia_hunt/mine/m0_density_report.txt', 'w').write("\n".join(out))
print("\nwritten: m0_density_report.txt")
