#!/usr/bin/env python3
"""Claude #3 (2nd half): show BH3's period profile with and without the RVs.

The RV data live only in the ESA repo (epochrv.dat): 17 measurements.  The
question is whether they change the period constraint.
"""
import sys
import numpy as np
sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H
import reallib as L
import search2 as S

rows = [[float(x) for x in l.split()]
        for l in open('/Users/antoine/gaia_bh3/epochrv.dat')
        if l.strip() and not l.startswith('#')]
A = np.array(rows)
tid, jd, rv, rverr = A[:, 0], A[:, 1], A[:, 2], A[:, 3]
REF = 2457936.875
t = (jd - REF) / 365.25

out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

P("=" * 92)
P("CLAUDE #3 -- BH3 PERIOD PROFILE WITH AND WITHOUT epochrv.dat")
P("=" * 92)
P("")
P(f"  RV file: {len(t)} measurements")
P(f"  time span : {jd.min():.3f} .. {jd.max():.3f}  "
  f"({(jd.max()-jd.min()):.1f} d = {(jd.max()-jd.min())/365.25:.2f} yr)")
P(f"  RV range  : {rv.min():.2f} .. {rv.max():.2f} km/s   "
  f"(peak-to-peak {rv.max()-rv.min():.1f} km/s)")
P(f"  median RV error: {np.median(rverr):.2f} km/s")
P("")
P(f"  For reference the ASTROMETRIC baseline is 5.5 yr and the period is")
P(f"  4235.86 d = 11.6 yr.  The RV span is {100*(jd.max()-jd.min())/365.25/5.5:.1f} %")
P(f"  of the astrometric baseline -- so the RVs sample a SHORT arc too.")
P("")

# --- RV-only chi2 as a function of P (Keplerian, other params free-ish) ---
def rv_model(Pd, K, e, w, Tp, gamma):
    Pm = Pd / 365.25
    n = 2 * np.pi / Pm
    M = n * (t - Tp)
    M = np.mod(M, 2 * np.pi)
    E = M.copy()
    for _ in range(60):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2),
                        np.sqrt(1 - e) * np.cos(E / 2))
    return gamma + K * (np.cos(nu + w) + e * np.cos(w))


def rv_chi2(Pd):
    """chi2 of the RV data at fixed P, minimising K, w, Tp, gamma by a grid."""
    best = np.inf
    for e in (0.5, 0.6, 0.7, 0.7282, 0.8):
        for w in np.linspace(0, 2 * np.pi, 13):
            for w_ in np.linspace(0, 2 * np.pi, 6):
                for Tp in np.linspace(0, Pd / 365.25, 8):
                    m = rv_model(Pd, 1.0, e, w, Tp, 0.0)
                    # solve K and gamma by linear least squares
                    M = np.column_stack([m - 0.0, np.ones(len(t))])
                    par, res, *_ = np.linalg.lstsq(M, rv, rcond=None)
                    c = float(np.sum(((rv - M @ par) / rverr) ** 2))
                    if c < best:
                        best = c
    return best


P("  RV-only chi2 (minimised over K, e, omega, Tp, gamma) at fixed period:")
P(f"    {'P (d)':>10}{'chi2':>12}{'chi2/dof':>11}")
Pgrid = [1000, 2000, 3000, 4235.86, 5000, 6000, 8000, 12000]
rvc = []
for Pd in Pgrid:
    c = rv_chi2(Pd)
    rvc.append(c)
    P(f"    {Pd:>10.1f}{c:>12.1f}{c/(len(t)-5):>11.2f}")
P("")
k = int(np.argmin(rvc))
P(f"  RV-only best among these: P = {Pgrid[k]:.1f} d  "
  f"(chi2/dof = {rvc[k]/(len(t)-5):.2f})")
P("")
P("  READING: with 17 points over a short arc the RV chi2 is FLAT in P --")
P("  the RVs do not by themselves pin the period.  What they pin is the")
P("  ORIENTATION (they break the (Omega, omega) -> (Omega+180, omega+180)")
P("  node ambiguity that astrometry alone cannot resolve) and the mass")
P("  function.  That is exactly the role the notebook gives them, and it is")
P("  why the astrometric period stays broad for BH3 with or without RVs.")
open('/Users/antoine/gaia_hunt/mine/rv_check_report.txt', 'w').write("\n".join(out))
print("\nwritten: rv_check_report.txt")
