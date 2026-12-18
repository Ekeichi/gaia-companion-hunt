#!/usr/bin/env python3
"""Fit the three flagged prerelease sources properly and compare with the
published orbits.  Verification by fitting, not by assumption.

Reported quantities (as Claude asked): P, e, a0, with uncertainties from a
bootstrap over TRANSITS (the correlation unit -- CCDs within a transit are not
independent, transits are).

Published references used:
  Gaia BH3        P = 4235.86 d, e = 0.7282, a1 = 27.304 mas  (Panuzzo+2024 / ESA nb)
  HD 114762 b     P =  83.9  d                                 (butler+2006 etc)
  Gaia-4 b        P = 571.3  d, e = 0.338, a0 = 0.312 mas     (Stefansson+2025)
"""
import sys
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H
import reallib as L

SOURCES = {
    4318465066420528000: ('Gaia BH3', 4235.86 / 365.25, 0.7282, 27.304),
    3937211745905473024: ('HD 114762', 83.9 / 365.25, None, None),
    1457486023639239296: ('Gaia-4 ?', 571.3 / 365.25, 0.338, 0.312),
}
GRID_P = np.exp(np.linspace(np.log(0.02), np.log(40.0), 220))
GRID_E = np.linspace(0.0, 0.92, 24)
GRID_M = np.arange(12) * 2 * np.pi / 12


def chi2_of(q, t, psi, pfac, y, w):
    P, e, M0 = np.exp(q[0]), q[1], q[2]
    if not (0.02 < P < 60) or not (0.0 <= e < 0.95):
        return 1e30
    D = H.full_columns(t, psi, pfac, P, e, M0)
    c, _ = H.wls_chi2(D, y, w)
    return c


def fit_source(sid, t, psi, pfac, y, sig, transit, verbose=False):
    w = 1.0 / sig**2
    # 1) grid
    best, bq = np.inf, None
    for e in GRID_E:
        for M0 in GRID_M:
            for P in GRID_P:
                D = H.full_columns(t, psi, pfac, P, e, M0)
                c, _ = H.wls_chi2(D, y, w)
                if c < best:
                    best, bq = c, (np.log(P), e, M0)
    # 2) local refine on (logP, e, M0)
    lo = [np.log(0.02), 0.0, -4 * np.pi]
    hi = [np.log(60.0), 0.945, 4 * np.pi]
    res = minimize(chi2_of, np.array(bq), args=(t, psi, pfac, y, w),
                   method='Powell', bounds=list(zip(lo, hi)),
                   options=dict(maxiter=4000, xtol=1e-8, ftol=1e-8))
    P, e, M0 = np.exp(res.x[0]), res.x[1], res.x[2]
    D = H.full_columns(t, psi, pfac, P, e, M0)
    c, p = H.wls_chi2(D, y, w)
    a0 = H.a1_from_coeffs(p[5:9])
    dof = len(y) - 9
    return dict(P=P, e=e, M0=M0, a0=a0, chi2=c, dof=dof,
                dchi2=chi2_of(np.array([np.log(1e3), 0, 0]), t, psi, pfac, y, w) - c
                if False else None, coef=p[5:9])


results = {}
for sid, (name, PubP, Pube, Puba0) in SOURCES.items():
    d = L.load_source(sid)
    t, psi, pfac, y, sig = d['t'], d['psi'], d['pfac'], d['al'], d['sig']
    tr = d['transit']
    f = fit_source(sid, t, psi, pfac, y, sig, tr)
    # bootstrap over transits
    rng = np.random.default_rng(7)
    utr = np.unique(tr)
    bs = []
    for _ in range(60):
        pick = rng.choice(utr, size=len(utr), replace=True)
        idx = np.concatenate([np.where(tr == k)[0] for k in pick])
        g = lambda q: chi2_of(q, t[idx], psi[idx], pfac[idx], y[idx], 1.0 / sig[idx]**2)
        r = minimize(g, np.array([np.log(f['P']), f['e'], f['M0']]),
                     method='Powell',
                     bounds=[(np.log(0.02), np.log(60)), (0, 0.945), (-4 * np.pi, 4 * np.pi)],
                     options=dict(maxiter=2000, xtol=1e-7, ftol=1e-7))
        Pb, eb = np.exp(r.x[0]), r.x[1]
        Db = H.full_columns(t[idx], psi[idx], pfac[idx], Pb, eb, r.x[2])
        _, pb = H.wls_chi2(Db, y[idx], 1.0 / sig[idx]**2)
        bs.append((Pb * 365.25, eb, H.a1_from_coeffs(pb[5:9])))
    bs = np.array(bs)
    results[sid] = (name, f, bs, (PubP, Pube, Puba0))
    print(f"\n{'='*84}\n{name}   source {sid}   G={d['gmag']:.2f}  N={len(y)}  "
          f"transits={len(utr)}\n{'='*84}")
    print(f"  my fit       P = {f['P']*365.25:10.2f} d   e = {f['e']:7.4f}   "
          f"a0 = {f['a0']:9.4f} mas")
    print(f"  bootstrap    P = {np.median(bs[:,0]):10.2f} +/- {bs[:,0].std():7.2f} d   "
          f"e = {np.median(bs[:,1]):7.4f} +/- {bs[:,1].std():.4f}   "
          f"a0 = {np.median(bs[:,2]):8.4f} +/- {bs[:,2].std():.4f} mas")
    print(f"  published    P = {PubP*365.25:10.2f} d   "
          f"e = {('%.4f' % Pube) if Pube is not None else '     ?':>7}   "
          f"a0 = {('%.4f mas' % Puba0) if Puba0 is not None else '        ?'}")
    print(f"  chi2/dof = {f['chi2']/f['dof']:.3f}   (vs {len(y)} points)")

print(f"\n{'='*84}\nSUMMARY vs published\n{'='*84}")
print(f"  {'source':>12}{'P_mine(d)':>12}{'P_pub(d)':>11}{'P_pull':>9}"
      f"{'e_mine':>9}{'e_pub':>8}{'a0_mine':>10}{'a0_pub':>9}")
for sid, (name, f, bs, (PubP, Pube, Puba0)) in results.items():
    pP, pE = f['P'] * 365.25, f['e']
    sP = bs[:, 0].std()
    print(f"  {name:>12}{pP:>12.2f}{PubP*365.25:>11.2f}"
          f"{((pP-PubP*365.25)/sP if sP>0 else 0):>9.2f}"
          f"{pE:>9.4f}{(Pube if Pube is not None else np.nan):>8}"
          f"{f['a0']:>10.4f}{(Puba0 if Puba0 is not None else np.nan):>9}")
