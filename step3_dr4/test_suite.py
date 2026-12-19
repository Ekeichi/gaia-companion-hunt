#!/usr/bin/env python3
"""Tests du code de la chasse (dr4lib + hunt), hors réseau, sur l'échantillon pre-release ESA.

  T1  orbites injectées dans une étoile sans compagnon : P, e, a0 retrouvés
  T2  la même étoile sans injection reste sous le seuil gelé
  T3  données réelles : la recherche aveugle retrouve HD 114762 (P à 1 %)
  T4  dr4lib.py et hunt.py sont bien ceux du pré-enregistrement

Code de sortie non nul si un test échoue.
"""
import json
import sys

import numpy as np

import dr4lib as D
from hunt import DAY, HERE, check_prereg, s_transit, stat

HOST = 435469040545191680        # G = 13,97, sans compagnon publié
INJECT = [                       # nom, P (j), e, a0 (mas)
    ('HD 114762', 83.90, 0.306, 1.850),
    ('Gaia-4', 571.30, 0.338, 0.312),
]
fails = []


def check(ok, name, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        fails.append(name)


def thiele_innes(a, inc=1.0, om=0.7, Om=2.1):
    """Constantes A, B, F, G (convention Gaia) d'une orbite d'orientation fixée."""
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
          f'T1 injection {name}', f"P {r['P'] * DAY:.1f}/{P_d} j  e {r['e']:.2f}/{e}  a0 {r['a0']:.3f}/{a0} mas")

d = D.residuals(HOST, prerelease=True)
fit = D.Fit(d)
r = fit.search()
r['s_tr'] = s_transit(d, fit, r)[0]
seuil = json.load(open(HERE / 'hunt' / 'threshold.json'))['candidat']['F']
check(stat(r) < seuil, 'T2 étoile seule sous le seuil', f'F = {stat(r):.1f} < {seuil:.1f}')

r = D.load(3937211745905473024, prerelease=True).search()
check(abs(r['P'] * DAY / 83.90 - 1) < 0.01, 'T3 HD 114762 réel', f"P {r['P'] * DAY:.2f}/83.90 j  a0 {r['a0']:.3f} mas")

check_prereg()
check(True, 'T4 empreintes du pré-enregistrement', 'dr4lib.py et hunt.py inchangés')

print('ÉCHECS : ' + ', '.join(fails) if fails else 'TOUS LES TESTS PASSENT')
sys.exit(1 if fails else 0)
