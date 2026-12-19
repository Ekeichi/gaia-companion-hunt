#!/usr/bin/env python3
"""Tests numériques de vérification d'un candidat (liste de preregistration.json).

  vet.py <source_id> [P_d e M0]   -> JSON sur la sortie standard

Sans solution donnée, relance la recherche. Calcule :
  profile   : meilleure période par cellule de fréquence, pic unique ou non, alias
  halves    : mêmes P, e, M0 ajustés sur chaque moitié des données (Thiele-Innes, a0, Δχ²)
  errors    : erreurs linéaires des Thiele-Innes et de a0, coupure NSS DR3 a0/σ > 158/√P
  psi       : gain d'un signal en angle de balayage seul (cos/sin kψ, k = 2..4)
"""
import json
import sys

import numpy as np

import dr4lib as D
from hunt import DAY, NU_PREC, psi_dchi2


def main(sid, sol=None):
    d = D.residuals(sid)
    fit = D.Fit(d)
    if sol is None:
        r = fit.search()
        P, e, M0 = r['P'], r['e'], r['M0']
    else:
        P, e, M0 = sol[0] / DAY, sol[1], sol[2]
    w = 1 / d['sig'] ** 2
    E = fit.cols(P, e, M0)
    c_best, p = D._wls(E, d['r'], w)
    span = float(np.ptp(d['t']))

    # profil : chi2 minimal par période (étape 1 de la recherche), sur toute la grille
    Pg = D.period_grid()
    eccs = np.array([0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9])
    PP, EE = (a.ravel() for a in np.meshgrid(Pg, eccs, indexing='ij'))
    cs = fit.scan(PP, EE)[0].reshape(len(Pg), len(eccs)).min(axis=1)
    nu, nu0 = 1 / Pg, 1 / P
    far = np.abs(nu - nu0) > 1 / span
    loc = [i for i in range(1, len(cs) - 1) if cs[i] <= cs[i - 1] and cs[i] <= cs[i + 1]]
    top = sorted(loc, key=lambda i: cs[i])[:6]
    profile = dict(
        dchi2_best_vs_next_peak=float(cs[far].min() - c_best),
        unique_peak=bool(cs[far].min() - c_best > 25),
        local_minima=[dict(P_d=round(Pg[i] * DAY, 2), dchi2_vs_best=round(float(cs[i] - c_best), 1),
                           nu_minus_best_cyc_yr=round(float(nu[i] - nu0), 3)) for i in top],
        aliases_of_best_cyc_yr={'1/an': 1.0, 'précession': round(NU_PREC, 3)})

    # moitiés : mêmes (P, e, M0), amplitudes réajustées sur chaque moitié
    halves = []
    for m in (d['t'] < np.median(d['t']), d['t'] >= np.median(d['t'])):
        ch, ph = D._wls(E[m], d['r'][m], w[m])
        halves.append(dict(a0=round(D.a0_from_AG(*ph), 4), coeffs=[round(float(x), 4) for x in ph],
                           dchi2=round(float(np.sum(w[m] * d['r'][m] ** 2) - ch), 1)))

    # erreurs linéaires (P, e, M0 fixés : sous-estimées) et coupure NSS DR3
    cov = np.linalg.inv((E * w[:, None]).T @ E) * max(c_best / (len(w) - 13), 1.0)
    draws = np.random.default_rng(0).multivariate_normal(p, cov, 2000)
    a0, sa0 = D.a0_from_AG(*p), float(np.std([D.a0_from_AG(*x) for x in draws]))
    errors = dict(a0=round(a0, 4), sigma_a0=round(sa0, 4), a0_over_sigma=round(a0 / sa0, 1),
                  nss_cut_158_over_sqrtP=round(158 / np.sqrt(P * DAY), 1),
                  passes_nss_a0_cut=bool(a0 / sa0 > 158 / np.sqrt(P * DAY)),
                  note='erreurs à P, e, M0 fixés, gonflées par le chi2 réduit si > 1 : borne basse')

    print(json.dumps(dict(source_id=sid, P_d=round(P * DAY, 3), e=round(e, 4), M0=round(M0, 4),
                          span_d=round(span * DAY, 1), n=len(w), dchi2=round(float(fit.chi2_null - c_best), 1),
                          dchi2_psi=round(psi_dchi2(sid), 1), profile=profile, halves=halves,
                          errors=errors), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    a = sys.argv[1:]
    main(int(a[0]), [float(x) for x in a[1:4]] if len(a) >= 4 else None)
