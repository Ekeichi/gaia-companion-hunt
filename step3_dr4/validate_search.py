#!/usr/bin/env python3
"""Validation of the corrected search (Claude #2/#3).

A. grid report (is the period grid fine enough?)
B. synthetic: inject a KNOWN orbit into a clean star, recover P, e, a0
C. real: HD 114762 and Gaia-4
"""
import sys
import numpy as np
sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H
import reallib as L
import search2 as S

out = []
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)

# ---------------------------------------------------------------- A
rep, Pn = S.grid_report()
P(rep)
P(f"  -> using {len(Pn)} period points")

CLEAN = 435469040545191680          # G = 13.97, no published companion
d = L.load_source(CLEAN)
TPL = dict(t_yr=d['t'], psi=d['psi'], pfac=d['pfac'], sigma=d['sig'], gmag=d['gmag'])

# ---------------------------------------------------------------- B
P("")
P("=" * 92)
P("B. SYNTHETIC -- inject a known orbit into a CLEAN star and recover it")
P("=" * 92)
P("")
P(f"  host: source {CLEAN}  G={d['gmag']:.2f}  N={len(d['t'])}  "
  f"transits={len(set(d['transit'].tolist()))}")
P("")
P(f"  {'injected':>26}{'P_rec(d)':>12}{'P_pub':>10}{'e_rec':>8}{'e_inj':>7}"
  f"{'a0_rec':>10}{'a0_inj':>9}{'dchi2':>11}{'ok?':>5}")

CASES = [("HD114762-like", 83.9 / 365.25, 0.30, 0.12),
         ("HD114762-strong", 83.9 / 365.25, 0.30, 1.00),
         ("Gaia-4-like", 571.3 / 365.25, 0.338, 0.312),
         ("eccentric", 1200.0 / 365.25, 0.70, 1.50)]
for name, Pdy, e_inj, a0_inj in CASES:
    sig, ref, tr = H.inject(TPL, Pdy, e_inj, a0_inj, seed=2024,
                            rng=np.random.default_rng(2024))
    y, s = H.add_noise(sig, TPL, seed=99)
    res = S.search(d['t'], d['psi'], d['pfac'], y, s, verbose=False)
    ok = "YES" if (abs(res['P'] - Pdy) / Pdy < 0.05 and
                   abs(res['a0'] - a0_inj) / a0_inj < 0.3) else "no"
    P(f"  {name:>26}{res['P']*365.25:>12.2f}{Pdy*365.25:>10.2f}"
      f"{res['e']:>8.3f}{e_inj:>7.3f}{res['a0']:>10.4f}{a0_inj:>9.4f}"
      f"{res['dchi2']:>11.1f}{ok:>5}")

# ---------------------------------------------------------------- C
P("")
P("=" * 92)
P("C. REAL -- the two published orbits with P well INSIDE the baseline")
P("=" * 92)
P("")
PUB = {1457486023639239296: ("Gaia-4",   571.3, 0.338, 0.312),
       3937211745905473024: ("HD 114762",  83.9, 0.32, None),
       4318465066420528000: ("Gaia BH3",  4235.86, 0.7282, 27.304)}
P(f"  {'source':>22}{'name':>12}{'P_rec(d)':>12}{'P_pub':>10}{'ratio':>8}"
  f"{'e_rec':>8}{'a0_rec':>10}{'a0_pub':>9}{'dchi2':>11}")
summary = []
for sid, (name, Pd, ed, a0d) in PUB.items():
    dd = L.load_source(sid)
    res = S.search(dd['t'], dd['psi'], dd['pfac'], dd['al'], dd['sig'])
    r = res['P'] * 365.25 / Pd
    P(f"  {sid:>22}{name:>12}{res['P']*365.25:>12.2f}{Pd:>10.2f}{r:>8.3f}"
      f"{res['e']:>8.3f}{res['a0']:>10.4f}"
      f"{(f'{a0d:9.4f}' if a0d is not None else '        ?')}{res['dchi2']:>11.1f}")
    summary.append((sid, name, res['P'] * 365.25, Pd, res['e'], res['a0'], a0d))

P("")
P("  NB: BH3's period EXCEEDS the 5.5 yr baseline, so a poor astrometric")
P("  period there is EXPECTED (Claude's point). HD 114762 and Gaia-4 are the")
P("  real tests: both have P well inside the baseline.")

open('/Users/antoine/gaia_hunt/mine/validate_search_report.txt', 'w').write("\n".join(out))
print("\nwritten: validate_search_report.txt")
