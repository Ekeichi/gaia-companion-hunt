#!/usr/bin/env python3
"""AUTOMATED TEST SUITE -- run BEFORE every campaign (Claude's item 5).

Three independent blocks:

  T1  KNOWN-ORBIT RECOVERY.  Inject the three published orbits into a clean
      host star and require P, e and a0 back within tolerance.  This is the
      test that catches a mis-specified search: it failed loudly while the
      M0/e refinement was wrong and passes now.

  T2  PER-TRANSIT OFFSET MUST BE OFF.  A free offset per transit absorbs any
      orbit (measured: 99.9981 % of an injected BH3 orbit), so the pipeline
      must never invoke it in detection.  This test fails if it is switched on.

  T3  NULL SANITY.  On a noiseless no-companion signal the statistic must be
      ~0, and the 5-parameter fit must recover chi2/dof ~ 1 on a clean star
      (i.e. the error source is consistent).

Exit code is non-zero if any test fails, so it can gate a campaign.
"""
import sys
import numpy as np
from paths import HERE  # noqa: E402
import huntlib as H
import reallib as L
import search2 as S

FAILS = []
LINES = []


def check(cond, name, detail=""):
    st = "PASS" if cond else "FAIL"
    if not cond:
        FAILS.append(name)
    LINES.append(f"  [{st}] {name}" + (f"   {detail}" if detail else ""))
    print(LINES[-1])


# what we search with
HOST = 435469040545191680          # G = 13.97, no published companion
BASELINE = 5.5                     # yr -- determines what is recoverable

# P WELL INSIDE the baseline: the period MUST come back.
RECOVERABLE = [
    # name,          P (d),    e,     a0 (mas), tolP, tolE, tola0
    ("HD 114762",      83.90, 0.306, 1.8499,  0.05, 0.20, 0.40),
    ("Gaia-4",        571.30, 0.338, 0.3120,  0.05, 0.20, 0.40),
]

# P EXCEEDS the baseline: the period is DEGENERATE by construction, so the
# test must check the FIT, not the period.  (Claude: "BH3 n'est pas le bon
# test ... sa periode depasse la duree d'observation, donc l'astrometrie
# seule la contraint mal, et des minima irreguliers sont normaux.")
DEGENERATE = [
    # name,          P (d),    e,      a0 (mas)
    ("Gaia BH3",    4235.86, 0.7282,  27.304),
]

d = L.load_source(HOST)
TPL = dict(t_yr=d['t'], psi=d['psi'], pfac=d['pfac'], sigma=d['sig'], gmag=d['gmag'])
HOST_PSI, HOST_PFAC, HOST_T, HOST_SIG = d['psi'], d['pfac'], d['t'], d['sig']

print("=" * 88)
print("T1  KNOWN-ORBIT RECOVERY (inject a published orbit, get it back)")
print("=" * 88)
for name, Pd, e_inj, a0_inj, trP, trE, tra0 in RECOVERABLE:
    sig, ref, truth = H.inject(TPL, Pd / 365.25, e_inj, a0_inj, seed=31337,
                               rng=np.random.default_rng(31337))
    y, s = H.add_noise(sig, TPL, seed=4242)
    res = S.search(HOST_T, HOST_PSI, HOST_PFAC, y, s)
    rP = res['P'] * 365.25 / Pd
    oke = abs(res['e'] - e_inj) < trE
    oka = abs(res['a0'] - a0_inj) / a0_inj < tra0
    check(abs(rP - 1) < trP and oke and oka, f"T1 {name} (P inside baseline)",
          f"P {res['P']*365.25:9.2f}/{Pd:.2f} (x{rP:.4f})  "
          f"e {res['e']:.3f}/{e_inj:.3f}  a0 {res['a0']:.4f}/{a0_inj:.4f}")

print()
print("  P EXCEEDS the baseline -> the period is degenerate BY CONSTRUCTION.")
print("  The correct test is that (a) the fit at the TRUE parameters is good")
print("  and (b) the search finds a statistically indistinguishable solution.")
print("  Demanding period recovery here would be testing physics, not code.")
for name, Pd, e_inj, a0_inj in DEGENERATE:
    sig, ref, truth = H.inject(TPL, Pd / 365.25, e_inj, a0_inj, seed=31337,
                               rng=np.random.default_rng(31337))
    y, s = H.add_noise(sig, TPL, seed=4242)
    ww = 1.0 / s**2
    dofl = len(HOST_T) - 9
    c5, _ = H.wls_chi2(H.astro_columns(HOST_T, HOST_PSI, HOST_PFAC), y, ww)
    c_inj, M_inj, p_inj = np.inf, None, None
    for M0 in np.linspace(0, 2*np.pi, 801, endpoint=False):
        cc, pp = H.wls_chi2(H.full_columns(HOST_T, HOST_PSI, HOST_PFAC,
                                           Pd/365.25, e_inj, M0), y, ww)
        if cc < c_inj:
            c_inj, M_inj, p_inj = cc, M0, pp
    res = S.search(HOST_T, HOST_PSI, HOST_PFAC, y, s)
    a0_true = H.a1_from_coeffs(p_inj[5:9])
    check(c_inj / dofl < 1.5,
          f"T1 {name} (P > baseline): fit at the TRUTH is good",
          f"chi2/dof = {c_inj/dofl:.4f}   a0 = {a0_true:.4f} mas "
          f"(injected {a0_inj})")
    check(res['chi2'] - c_inj < 5.0,
          f"T1 {name} (P > baseline): no better solution exists",
          f"search found P={res['P']*365.25:.0f} d e={res['e']:.3f} "
          f"a0={res['a0']:.3f}, dchi2 vs truth = {res['chi2']-c_inj:+.1f}")

print()
print("=" * 88)
print("T2  PER-TRANSIT OFFSET MUST BE OFF")
print("=" * 88)
import inspect
src = inspect.getsource(S)
uses_pt = any(tok in src for tok in ("transit_matrix", "detect_robust",
                                     "per_transit", "pertransit"))
check(not uses_pt, "T2a search2.py does not use a per-transit offset",
      "(nothing to remove -- never invoked)")
check(not hasattr(S, "detect_robust"),
      "T2b no per-transit-offset entry point exposed")
# and measure the damage it WOULD do, so the guard has teeth
sig, ref, _ = H.inject(TPL, 4235.86 / 365.25, 0.7282, 27.304, seed=7,
                       rng=np.random.default_rng(7))
y, s = H.add_noise(sig, TPL, seed=8)
plain = S.search(HOST_T, HOST_PSI, HOST_PFAC, y, s)['dchi2']
M, tid = L.transit_matrix(dict(t=HOST_T, transit=d['transit']))
robust, _, _ = L.detect_robust(HOST_T, HOST_PSI, HOST_PFAC, y, s, M,
                               dict(periods=np.array([4235.86 / 365.25]),
                                    eccs=np.array([0.7282]),
                                    m0s=np.array([0.0])))
pct = 100.0 * (1 - robust / plain) if plain > 0 else 0.0
check(pct > 90.0, "T2c per-transit offset demonstrably destroys orbits",
      f"removes {pct:.2f} % of an injected BH3 orbit "
      f"(plain {plain:.0f} -> robust {robust:.1f})")

print()
print("=" * 88)
print("T3  NULL AND ERROR-SOURCE SANITY")
print("=" * 88)
# noiseless no-companion -> statistic must vanish
al0, _ = H.simulate_along_scan(HOST_T, HOST_PSI, [], mstar=1.0, rstar=1.0,
                               parallax=2.0, mu_alpha=20.0, mu_delta=-15.0,
                               parallax_factor=HOST_PFAC, sigma_ueva=0.0,
                               seed=11)
al0 = np.asarray(al0, dtype=float)
w = 1.0 / HOST_SIG**2
c5, _ = H.wls_chi2(H.astro_columns(HOST_T, HOST_PSI, HOST_PFAC), al0, w)
D = H.full_columns(HOST_T, HOST_PSI, HOST_PFAC, 300.0 / 365.25, 0.3, 0.0)
c9, _ = H.wls_chi2(D, al0, w)
check(c5 - c9 < 1e-6,
      "T3a noiseless no-companion gives dchi2 = 0",
      f"dchi2 = {c5-c9:.3e}")

# error source consistency: chi2/dof of the 5-param fit on clean stars
clean = [4318465066420528000]  # placeholder replaced below
print()
print("  error-source check on the prerelease clean stars (chi2/dof of the")
print("  5-parameter fit; a companion makes it >> 1, that is expected):")
from astropy.table import Table
T = Table.read(str(H.PRERELEASE), format='votable')
ex = np.asarray(T['agis_source_excess_noise'], dtype=float)
sid = np.asarray(T['source_id'])
clean_ids = sorted(set(sid[ex == 0].tolist()))
nok = 0
for s0 in clean_ids:
    dd = L.load_source(s0)
    ww = 1.0 / dd['sig']**2
    cc, _ = H.wls_chi2(H.astro_columns(dd['t'], dd['psi'], dd['pfac']),
                       dd['al'], ww)
    v = cc / (len(dd['t']) - 5)
    LINES.append(f"       {s0:>22}  chi2/dof = {v:.3f}")
    if 0.7 < v < 1.5:
        nok += 1
check(nok == len(clean_ids),
      "T3b prerelease errors give chi2/dof ~ 1 on all clean stars",
      f"{nok}/{len(clean_ids)} in [0.7, 1.5]")

# T4 -- the code the hunt actually runs (dr4lib: 6p DR4 fit + (I - H) projection), no network
import dr4lib as D  # noqa: E402
r4 = D.load(3937211745905473024, prerelease=True).search()     # HD 114762
check(abs(r4['P'] * 365.25 / 83.90 - 1) < 0.01,
      "T4 dr4lib blind search recovers HD 114762 (P within 1 %)",
      f"P {r4['P'] * 365.25:.2f}/83.90 d  a0 {r4['a0']:.3f} mas")

print()
print("=" * 88)
if FAILS:
    print(f"RESULT: {len(FAILS)} FAILED -> {FAILS}")
    print("DO NOT start a campaign.")
else:
    print("RESULT: ALL TESTS PASSED -- cleared to run a campaign")
print("=" * 88)
open(f'{HERE}/test_suite_report.txt', 'w').write(
    "\n".join(LINES))
sys.exit(1 if FAILS else 0)
