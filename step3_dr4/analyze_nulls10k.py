#!/usr/bin/env python3
"""10,008-null calibration, with EXACT binomial (Clopper-Pearson) intervals.

Extrapolation policy (review point 2): with n = 10,008 nulls the smallest
false-positive rate that can be *measured* is 1/10008 = 1.0e-4.  Anything
smaller is extrapolation and is reported ONLY as an explicitly labelled
extrapolation with its own caveat, not as a result.
"""
import json
import numpy as np
from scipy.stats import beta, norm

HERE = '/Users/antoine/gaia_hunt/mine'
z = np.load(f'{HERE}/nulls10k_results.npz', allow_pickle=True)
meta = [json.loads(m) for m in z['meta']]
d = z['dchi2']
n = len(d)
print("=" * 92)
print(f"10,008-NULL CALIBRATION  (n = {n})   white-Gaussian null, identical recipe to v1")
print("=" * 92)
print()
print(f"  mean {d.mean():.3f}   sd {d.std():.3f}   median {np.median(d):.3f}")
print(f"  min {d.min():.2f}  max {d.max():.2f}")
print()


def cp(k, nn, conf=0.95):
    """Clopper-Pearson exact interval."""
    a = 1 - conf
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, nn - k + 1)
    hi = 1.0 if k == nn else beta.ppf(1 - a / 2, k + 1, nn - k)
    return lo, hi


print("  FPR with EXACT 95% Clopper-Pearson intervals, at candidate thresholds")
print()
print(f"  {'threshold':>10}{'k above':>9}{'FPR':>11}{'95% CI lower':>15}{'95% CI upper':>15}"
      f"{'1 FP per N stars':>19}")
print("  " + "-" * 92)
tabs = {}
for t in (18, 20, 21, 22, 23, 24, 25, 26, 28, 30, 35, 40, 50, 60):
    k = int((d > t).sum())
    p = k / n
    lo, hi = cp(k, n)
    per = "  > 1e5" if p == 0 else f"{1/p:,.0f}"
    print(f"  {t:>10.0f}{k:>9d}{p:>11.2e}{lo:>15.2e}{hi:>15.2e}{per:>19}")
    tabs[int(t)] = dict(k=k, fpr=p, lo=lo, hi=hi)
print()
print("  Reading of the 95% intervals:")
print("   * At the v1 threshold (25) the data give k ="
      f" {tabs[25]['k']} of {n}, i.e. FPR = {tabs[25]['fpr']:.2e}"
      f" with 95% CI [{tabs[25]['lo']:.1e}, {tabs[25]['hi']:.1e}].")
print("   * The interval is what the review asked for, and it is WIDE: with 0 or 1")
print("     events the upper limit is what is actually constrained, not the point")
print("     estimate. That is why the earlier 0.30% should have been quoted as an")
print("     upper bound, not a rate.")
print()
print("  WHERE THE DATA STOP SUPPORTING ANY NUMBER")
print(f"   n = {n} -> the smallest resolvable FPR is 1/{n} = {1/n:.2e}.")
print("   Any threshold whose expected count is < 1 is extrapolation. In this run")
print("   that is every threshold above the maximum observed null value:")
print(f"       max null dchi2 = {d.max():.3f}")
print("   A Gumbel tail was fitted to v1 and used to quote thresholds at FPR 1e-5,")
print("   1e-6 and 1e-7 (46, 53, 60).  THOSE ARE RETRACTED: they are extrapolations")
print("   of a fit through a distribution that the real-data test showed to be the")
print("   wrong shape entirely (see threshold_v2.json).  They should never have been")
print("   printed without that caveat.")
print()

# per-template
tpl = np.array([m['tpl'] for m in meta])
print("  per-template consistency (should all agree if the statistic is clean)")
print(f"  {'tpl':>4}{'N':>6}{'med':>8}{'p99':>8}{'max':>8}{'k(dchi2>25)':>13}")
print("  " + "-" * 50)
for t in sorted(set(tpl.tolist())):
    v = d[tpl == t]
    print(f"  {t:>4}{len(v):>6}{np.median(v):>8.2f}{np.percentile(v,99):>8.2f}"
          f"{v.max():>8.2f}{int((v>25).sum()):>13}")
print()

# what the timing actually was
print("  TIMING (review point 2 asked to check the 7 h estimate)")
print("   * measured single-core cost of one detection statistic on the FROZEN grid")
print("     (150 P x 5 e x 6 M0 = 4500 cells): 0.922 s, not 2.4 s.")
print("   * the 2.4 s figure came from the earlier 190x6x8 = 9120-cell grid, which")
print("     is NOT the grid the campaign or the threshold used.")
print(f"   * 10,008 nulls at 0.922 s = {10008*0.922/3600:.2f} h single-core;")
print("     wall-clock on 8 workers was ~0.7 h (observed 4.0-4.5 statistics/s")
print("     while the machine was shared with other work).")

json.dump(dict(n=n, mean=float(d.mean()), sd=float(d.std()),
               median=float(np.median(d)), max=float(d.max()),
               thresholds=tabs, smallest_resolvable_fpr=1.0 / n,
               retracted_extrapolation="Gumbel thresholds at FPR<=1e-5 (46, 53, 60)"),
          open(f'{HERE}/nulls10k_summary.json', 'w'), indent=1)
print("\nwritten: nulls10k_summary.json")
