#!/usr/bin/env python3
"""Prédictions pour le suivi (tirages MCMC s_tr, prior natif et e <= 0,95) :
  - dates des prochains périastres et apoastres,
  - compagnon sombre : vitesse radiale de la primaire (au signe près : ω, Ω ambigus sans VR), variation 2027-2029,
  - compagnon lumineux (branche q ≈ 0,7 de mass.json) : K1, K2 et séparation projetée à l'apoastre 2028.
"""
import json
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
DAY, PLX = 365.25, 12.198
z = np.load(os.path.join(OUT, 'mcmc_s_tr.npz'))
best = json.load(open(os.path.join(OUT, 'fit_results.json')))['best']
t0 = best['Tp_yr_rel_2017p5'] + 2017.5 + best['M0'] / (2 * np.pi) * best['P_d'] / DAY   # 2017.5 + t[0] : M = M0 à t[0]
rng = np.random.default_rng(5)
idx = rng.choice(len(z['e']), 3000, replace=False)
P = np.exp(z['lnP'][idx]) / DAY
e, M0, C = z['e'][idx], z['M0'][idx], z['coeffs'][idx]
Tp = t0 - M0 / (2 * np.pi) * P                     # un périastre (années calendaires)
nxt = Tp + np.ceil((2027.0 - Tp) / P) * P - P      # dernier périastre avant 2027
nxt2 = nxt + P


def ecc_anom(M, e):
    E = M + 0.85 * e * np.sign(np.sin(M))
    for _ in range(80):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def rv_dark(tt, P, e, Tp, C):
    """Vitesse radiale de la primaire (km/s, au signe près) pour un compagnon sombre : a1 = a0/ϖ."""
    B, G, A, F = C.T
    k = (A * A + B * B + F * F + G * G) / 2
    j = A * G - B * F
    a0 = np.sqrt(k + np.sqrt(np.maximum(k * k - j * j, 0)))
    inc = np.arccos(np.clip(j / a0 ** 2, -1, 1))
    om = (np.arctan2(B - F, A + G) + np.arctan2(-B - F, A - G)) / 2
    K = 2 * np.pi * a0 / PLX * np.sin(inc) / (P * np.sqrt(1 - e ** 2)) * 4.740470
    M = 2 * np.pi * (tt[:, None] - Tp) / P
    E = ecc_anom(np.mod(M, 2 * np.pi), e)
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return K * (np.cos(nu + om) + e * np.cos(om)), K


tt = np.linspace(2027.0, 2030.5, 701)
v, K = rv_dark(tt, P, e, Tp, C)
pre = (tt[:, None] < nxt2 - 0.15)                   # avant le prochain passage
dv_pre = np.array([np.ptp(v[pre[:, i], i]) for i in range(len(idx))])
dv_all = np.ptp(v, axis=0)
q = lambda x: [round(float(y), 3) for y in np.percentile(x, [2.5, 16, 50, 84, 97.5])]
sel = e <= 0.95


# séparation projetée de l'orbite relative pour la branche lumineuse : photocentre x a_rel/a0
def photocentre(tt, P, e, Tp, C):
    M = 2 * np.pi * (tt - Tp) / P
    E = ecc_anom(np.mod(M, 2 * np.pi), e)
    X, Y = np.cos(E) - e, np.sqrt(1 - e ** 2) * np.sin(E)
    B, G, A, F = C.T
    return np.hypot(B * X + G * Y, A * X + F * Y)


lum = json.load(open(os.path.join(OUT, 'mass.json')))['luminous_branch']
M1l, M2l = lum['M1_luminous']['med'], lum['M2_luminous']['med']
a_rel_mas = ((M1l + M2l) * P ** 2) ** (1 / 3) * PLX
a0s = np.array([np.sqrt((c[2] ** 2 + c[0] ** 2 + c[3] ** 2 + c[1] ** 2) / 2 + np.sqrt(max(((c ** 2).sum() / 2) ** 2 - (c[2] * c[1] - c[0] * c[3]) ** 2, 0))) for c in C])
apo = nxt + P / 2
sep_apo = photocentre(apo, P, e, nxt, C) * a_rel_mas / a0s
sep_2027 = photocentre(np.full_like(P, 2027.5), P, e, nxt, C) * a_rel_mas / a0s
inc = np.degrees(np.arccos(np.clip([(c[2] * c[1] - c[0] * c[3]) / a ** 2 for c, a in zip(C, a0s)], -1, 1)))
Ktot_l = 2 * np.pi * a_rel_mas / PLX * np.sin(np.radians(inc)) / (P * np.sqrt(1 - e ** 2)) * 4.740470
out = dict(
    last_periastron_before_2027=q(nxt), next_periastron=q(nxt2), next_periastron_e_le_0p95=q(nxt2[sel]),
    apastron_between=q(apo),
    dark=dict(K1_kms=q(K), K1_kms_e_le_0p95=q(K[sel]), rv_ptp_2027_to_2030p5_kms=q(dv_all),
              rv_ptp_2027_until_0p15yr_before_periastron_kms=q(dv_pre),
              rv_ptp_pre_e_le_0p95=q(dv_pre[sel])),
    luminous=dict(M1=M1l, M2=M2l, a_rel_mas=q(a_rel_mas), K1_kms=q(Ktot_l * M2l / (M1l + M2l)), K2_kms=q(Ktot_l * M1l / (M1l + M2l)),
                  sep_at_apastron_mas=q(sep_apo), sep_2027p5_mas=q(sep_2027)))
json.dump(out, open(os.path.join(OUT, 'followup.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
