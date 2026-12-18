#!/usr/bin/env python3
"""Analyse the 10,000-null recalibration (corrected search).

Exact binomial (Clopper-Pearson) intervals, and an explicit statement of where
the data stop supporting a number.  Also prints the OLD (void) values so the
change in the statistic is visible.
"""
import numpy as np
from scipy.stats import beta

HERE = '/Users/antoine/gaia_hunt/mine'
z = np.load(f'{HERE}/nulls_new_results.npz', allow_pickle=True)
d = z['dchi2']
n = len(d)

L = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); L.append(s)


def cp(k, nn, conf=0.95):
    a = 1 - conf
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, nn - k + 1)
    hi = 1.0 if k == nn else beta.ppf(1 - a / 2, k + 1, nn - k)
    return lo, hi


P("=" * 96)
P(f"NULL RECALIBRATION -- CORRECTED SEARCH (search2_v1), n = {n}")
P("=" * 96)
P("")
P("  VOID, for comparison -- the previous run used the OLD search")
P("  (log-uniform period grid, no eccentricity refinement):")
P("      1002 nulls, median 12.4, p99 23.3, p99.9 25.8, max 26.0")
P("  Those numbers describe a different statistic and are not reusable.")
P("")
P(f"  THIS run (corrected search, frequency-uniform grid, joint e/M0 refine):")
P(f"      mean   {d.mean():9.3f}")
P(f"      median {np.median(d):9.3f}")
P(f"      sd     {d.std():9.3f}")
P(f"      max    {d.max():9.3f}")
P("")
for q in (50, 90, 99, 99.9, 99.99):
    P(f"      p{q:<6} {np.percentile(d, q):9.3f}")
P("")
P("  FPR at candidate thresholds, with EXACT 95% Clopper-Pearson intervals")
P("")
P(f"  {'thr':>8}{'k above':>9}{'FPR':>12}{'95% lo':>12}{'95% hi':>12}"
  f"{'1 FP per N stars':>18}")
P("  " + "-" * 76)
for t in (20, 25, 30, 35, 40, 50, 60, 80, 100):
    k = int((d > t).sum())
    p = k / n
    lo, hi = cp(k, n)
    per = "> 1e5" if p == 0 else f"{1/p:,.0f}"
    P(f"  {t:>8.0f}{k:>9d}{p:>12.3e}{lo:>12.2e}{hi:>12.2e}{per:>18}")
P("")
P(f"  Smallest RESOLVABLE false-positive rate with n = {n}: {1/n:.2e}")
P(f"  Highest observed null value: {d.max():.3f}")
P("  A threshold above that is an extrapolation and is NOT quoted.")
P("")
P("  REMINDER (Claude, previous review point 5): the DEFINITIVE threshold must")
P("  come from REAL DR4 stars, not from these synthetic nulls.  This run")
P("  characterises the statistic; it does not freeze a threshold.")
open(f'{HERE}/nulls_new_report.txt', 'w').write("\n".join(L))
print("\nwritten: nulls_new_report.txt")
