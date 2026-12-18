#!/usr/bin/env python3
"""Why does T1 (BH3-like injection into a clean star) fail?

Compare the chi2 the search finds against the chi2 AT the injected truth.
"""
import sys
import numpy as np
sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H
import reallib as L
import search2 as S

HOST = 435469040545191680
d = L.load_source(HOST)
TPL = dict(t_yr=d['t'], psi=d['psi'], pfac=d['pfac'], sigma=d['sig'], gmag=d['gmag'])
t, psi, pfac, sig = d['t'], d['psi'], d['pfac'], d['sig']
w = 1.0 / sig**2
dof = len(t) - 9

Pd, e_inj, a0_inj = 4235.86, 0.7282, 27.304
sig_arr, ref, truth = H.inject(TPL, Pd / 365.25, e_inj, a0_inj, seed=31337,
                               rng=np.random.default_rng(31337))
y, s = H.add_noise(sig_arr, TPL, seed=4242)
w = 1.0 / s**2

print("=" * 90)
print("DEBUG T1 -- BH3-like injection into a clean star")
print("=" * 90)
print()
print("  injected truth object:")
for k, v in (truth.items() if isinstance(truth, dict) else []):
    print(f"     {k} = {v}")
print()

c5, _ = H.wls_chi2(H.astro_columns(t, psi, pfac), y, w)
print(f"  5-param chi2/dof = {c5/(len(t)-5):.4f}")
print()

# chi2 at the injected parameters, minimised over M0 finely
c_inj = np.inf
M_inj = None
for M0 in np.linspace(0, 2*np.pi, 4001, endpoint=False):
    D = H.full_columns(t, psi, pfac, Pd/365.25, e_inj, M0)
    c, p = H.wls_chi2(D, y, w)
    if c < c_inj:
        c_inj, M_inj, p_inj = c, M0, p
print(f"  chi2 at the INJECTED (P, e), best M0 = {M_inj:.4f} rad:")
print(f"     chi2/dof = {c_inj/dof:9.4f}    "
      f"dchi2 = {c5-c_inj:12.1f}    a0 = {H.a1_from_coeffs(p_inj[5:9]):.4f} mas")
print()

res = S.search(t, psi, pfac, y, s)
print(f"  what the SEARCH returns:")
print(f"     P = {res['P']*365.25:10.2f} d   e = {res['e']:.4f}   "
      f"M0 = {res['M0']:.4f}")
print(f"     chi2/dof = {res['chi2']/dof:9.4f}    "
      f"dchi2 = {res['dchi2']:12.1f}    a0 = {res['a0']:.4f} mas")
print()
print(f"  --> the search %s than the truth" %
      ("found a BETTER chi2" if res['chi2'] < c_inj
       else "found a WORSE chi2 (it MISSED the truth)"))
print(f"      difference = {res['chi2'] - c_inj:+.1f} in chi2 "
      f"({100*(res['chi2']-c_inj)/c_inj:+.4f} %)")
print()

# is the injected P representable on the grid at all?
Pn, dnu = S.period_grid()
nu_inj = 365.25 / Pd
print(f"  injected nu = {nu_inj:.5f} /yr ; grid nu range "
      f"{1/Pn.max():.5f} .. {1/Pn.min():.5f} ; step {dnu:.5f}")
near = Pn[np.argmin(np.abs(1.0/Pn - nu_inj))]*365.25
print(f"  nearest grid period = {near:.2f} d  "
      f"({100*(near-Pd)/Pd:+.2f} % from the injected one)")
print(f"  grid points per peak = {1/(S.BASELINE_YR*dnu):.1f}")
