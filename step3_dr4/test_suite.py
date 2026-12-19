#!/usr/bin/env python3
"""Tests of the hunt code (dr4lib + hunt), offline, on the ESA pre-release sample.

  T1  orbits injected into a star with no companion: P, e, a0 recovered
  T2  the same star without injection stays below the frozen threshold
  T3  real data: the blind search recovers HD 114762 (P within 1%)
  T4  dr4lib.py and hunt.py are the ones in the pre-registration

Non-zero exit code if a test fails.
"""
import json
import sys

import numpy as np

import dr4lib as D
from hunt import DAY, HERE, check_prereg, s_transit, stat

HOST = 435469040545191680        # G = 13.97, no published companion
INJECT = [                       # name, P (d), e, a0 (mas)
    ('HD 114762', 83.90, 0.306, 1.850),
    ('Gaia-4', 571.30, 0.338, 0.312),
]
fails = []


def check(ok, name, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        fails.append(name)


def thiele_innes(a, inc=1.0, om=0.7, Om=2.1):
    """Thiele-Innes constants A, B, F, G (Gaia convention) for an orbit of fixed orientation."""
    c, s = np.cos, np.sin
    A = a * (c(om) * c(Om) - s(om) * s(Om) * c(inc))
    B = a * (c(om) * s(Om) + s(om) * c(Om) * c(inc))
    F = -a * (s(om) * c(Om) + c(om) * s(Om) * c(inc))
    G = -a * (s(om) * s(Om) - c(om) * c(Om) * c(inc))
    return A, B, F, G


for name, P_d, e, a0 in INJECT:
    d = D.residuals(HOST, prerelease=True)
    A, B, F, G = thiele_innes(a0)
    d['r'] = d['r'] + D.project(D.orbit_cols(P_d / DAY, e, 1.3, d['t'], d['psi']) @ [B, G, A, F], d['X'], d['K'])
    r = D.Fit(d).search()
    check(abs(r['P'] * DAY / P_d - 1) < 0.05 and abs(r['e'] - e) < 0.2 and abs(r['a0'] / a0 - 1) < 0.4,
          f'T1 injection {name}', f"P {r['P'] * DAY:.1f}/{P_d} d  e {r['e']:.2f}/{e}  a0 {r['a0']:.3f}/{a0} mas")

d = D.residuals(HOST, prerelease=True)
fit = D.Fit(d)
r = fit.search()
r['s_tr'] = s_transit(d, fit, r)[0]
seuil = json.load(open(HERE / 'hunt' / 'threshold.json'))['candidat']['F']
check(stat(r) < seuil, 'T2 lone star below threshold', f'F = {stat(r):.1f} < {seuil:.1f}')

r = D.load(3937211745905473024, prerelease=True).search()
check(abs(r['P'] * DAY / 83.90 - 1) < 0.01, 'T3 real HD 114762', f"P {r['P'] * DAY:.2f}/83.90 d  a0 {r['a0']:.3f} mas")

check_prereg()
check(True, 'T4 pre-registration hashes', 'dr4lib.py and hunt.py unchanged')

print('FAILED: ' + ', '.join(fails) if fails else 'ALL TESTS PASSED')
sys.exit(1 if fails else 0)
