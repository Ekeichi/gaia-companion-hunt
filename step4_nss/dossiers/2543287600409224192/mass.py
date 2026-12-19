#!/usr/bin/env python3
"""Masses par Monte-Carlo : M1 (Mann et al. 2019, M_Ks), orbite (MCMC s_tr, bootstrap), parallaxe corrigée
de l'orbite et du biais DR4, puis M2 compagnon sombre, et les solutions à compagnon lumineux (séquence de
Mamajek pour M_G, BP-RP en fonction de M_Ks) confrontées à la position CMD de la source.

  python mass.py   (lit mcmc_s_tr.npz, mcmc_s_ccd.npz, boot.npy, ext/mamajek.txt) -> mass.json
"""
import json
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7)
MJ = 1 / 1047.57                        # M☉ -> M_Jup
KS, sKS, G_APP = 11.160, 0.021, 14.982865
PLX6, sPLX, BIAS = 12.386168, 0.0607, -0.0619
BP_RP = 2.8644

# ── relations ──────────────────────────────────────────────────────────────
MANN = [-0.642, -0.208, -8.43e-4, 7.87e-3, 1.42e-4, -2.13e-4]       # Mann et al. 2019, n = 5, sans [Fe/H]


def mann_mass(mks):
    x = mks - 7.5
    return 10 ** sum(a * x ** i for i, a in enumerate(MANN))


_mk = np.linspace(4.0, 11.0, 2001)
_mm = mann_mass(_mk)                     # décroissante


def mks_of_mass(m):
    return np.interp(m, _mm[::-1], _mk[::-1], left=np.nan, right=np.nan)


rows = []
for line in open(os.path.join(OUT, 'ext/mamajek.txt')):
    tok = line.split()
    if len(tok) > 30 and tok[0][:1] in 'KM' and tok[0].endswith('V') and not line.startswith('#'):
        try:
            rows.append([float(tok[i]) for i in (22, 13, 11, 12)])     # M_Ks, M_G, Bp-Rp, G-Rp
        except ValueError:
            pass
    if tok and tok[0] == 'M9.5V':
        break
TAB = np.array(sorted(rows))


def phot(mks):
    """M_G, M_BP, M_RP d'une naine de séquence principale (Mamajek), NaN hors table (M_Ks > 10.5 : sombre)."""
    mg = np.interp(mks, TAB[:, 0], TAB[:, 1], right=np.nan)
    bprp = np.interp(mks, TAB[:, 0], TAB[:, 2], right=np.nan)
    grp = np.interp(mks, TAB[:, 0], TAB[:, 3], right=np.nan)
    return mg, mg - grp + bprp, mg - grp


def flux(m):
    return np.where(np.isfinite(m), 10 ** (-0.4 * np.nan_to_num(m, nan=99.0)), 0.0)


def addmag(m1, m2):
    return -2.5 * np.log10(flux(m1) + flux(m2))


def campbell_a_inc(c):
    B, G, A, F = c.T
    k = (A * A + B * B + F * F + G * G) / 2
    j = A * G - B * F
    a = np.sqrt(k + np.sqrt(np.maximum(k * k - j * j, 0)))
    return a, np.degrees(np.arccos(np.clip(j / a ** 2, -1, 1)))


def ti(a, om, Om, ci):
    si = np.sqrt(1 - ci ** 2)
    A = a * (np.cos(om) * np.cos(Om) - np.sin(om) * np.sin(Om) * ci)
    B = a * (np.cos(om) * np.sin(Om) + np.sin(om) * np.cos(Om) * ci)
    F = -a * (np.sin(om) * np.cos(Om) + np.cos(om) * np.sin(Om) * ci)
    G = -a * (np.sin(om) * np.sin(Om) - np.cos(om) * np.cos(Om) * ci)
    return np.array([A, B, F, G])


def jac(a, om, Om, ci, h=1e-6):
    """|∂(A,B,F,G)/∂(a, ω, Ω, cos i)| : passe du prior plat en Thiele-Innes au prior isotrope, a0 uniforme."""
    x = np.array([a, om, Om, ci])
    Jm = np.stack([(ti(*(x + h * np.eye(4)[k][:, None])) - ti(*(x - h * np.eye(4)[k][:, None]))) / (2 * h)
                   for k in range(4)], axis=1)          # (4 sorties, 4 entrées, n)
    return np.abs(np.linalg.det(np.moveaxis(Jm, -1, 0)))


# ── échantillons d'orbite ──────────────────────────────────────────────────
def load(name):
    z = np.load(os.path.join(OUT, f'mcmc_{name}.npz'))
    c = z['coeffs']
    a0, inc = campbell_a_inc(c)
    B, G, A, F = c.T
    wpO, wmO = np.arctan2(B - F, A + G), np.arctan2(-B - F, A - G)
    om, Om = (wpO + wmO) / 2, (wpO - wmO) / 2
    J = jac(a0, om, Om, np.cos(np.radians(inc)))
    dplx = rng.normal(z['dplx'].mean(), z['dplx'].std(), len(c))
    return dict(P=np.exp(z['lnP']) / 365.25, e=z['e'], a0=a0, inc=inc, dplx=dplx, w_iso=1 / J)


S = {'mcmc_s_tr': load('s_tr'), 'mcmc_s_ccd': load('s_ccd')}
bt = np.load(os.path.join(OUT, 'boot.npy'))
S['bootstrap'] = dict(P=bt[:, 0] / 365.25, e=bt[:, 1], a0=bt[:, 2], inc=bt[:, 3],
                      dplx=rng.normal(-0.25, 0.016, len(bt)), w_iso=np.ones(len(bt)))

# ── tirages communs : parallaxe, M_Ks ───────────────────────────────────────
def draws(n):
    plx = PLX6 + rng.normal(0, sPLX, n) - BIAS + rng.normal(0, 0.02, n)   # biais DR4 : incertitude ad hoc 0,02 mas
    return plx, KS + rng.normal(0, sKS, n)


def m2_dark(alpha, P, M1):
    """α³/P² = M2³/(M1+M2)² (compagnon sans lumière), bissection vectorielle."""
    f = alpha ** 3 / P ** 2
    lo, hi = np.full_like(f, 1e-5), np.full_like(f, 5.0)
    for _ in range(80):
        mid = (lo + hi) / 2
        big = mid ** 3 / (M1 + mid) ** 2 > f
        hi, lo = np.where(big, mid, hi), np.where(big, lo, mid)
    return (lo + hi) / 2


M2G = np.linspace(0.01, 0.6, 600)


def luminous_roots(alpha, P, mks_tot):
    """Toutes les solutions (M1, M2) de deux naines MS : flux Ks total = observé et α = a (B - β_G)."""
    out = []
    for al, p, mk in zip(alpha, P, mks_tot):
        mk2 = mks_of_mass(M2G)
        f2 = flux(np.where(mk2 <= 10.5, mk2, np.nan))          # sous M9.5V : sombre
        f1 = 10 ** (-0.4 * mk) - f2
        ok = f1 > 0
        mk1 = np.where(ok, -2.5 * np.log10(np.where(ok, f1, 1)), np.nan)
        M1 = mann_mass(mk1)
        g1, _, _ = phot(mk1)
        g2, _, _ = phot(np.where(mk2 <= 10.5, mk2, np.nan))
        beta = flux(g2) / (flux(g1) + flux(g2))
        a = ((M1 + M2G) * p ** 2) ** (1 / 3)
        r = a * (M2G / (M1 + M2G) - beta) - al
        k = np.flatnonzero(ok[:-1] & ok[1:] & (np.sign(r[:-1]) != np.sign(r[1:])))
        roots = []
        for i in k:
            t = r[i] / (r[i] - r[i + 1])
            m2 = M2G[i] + t * (M2G[i + 1] - M2G[i])
            m1 = M1[i] + t * (M1[i + 1] - M1[i])
            mk1i, mk2i = mk1[i] + t * (mk1[i + 1] - mk1[i]), mks_of_mass(m2)
            G1, BP1, RP1 = phot(mk1i)
            G2, BP2, RP2 = phot(mk2i if mk2i <= 10.5 else np.nan)
            roots.append((m1, m2, float(addmag(G1, G2)), float(addmag(BP1, BP2) - addmag(RP1, RP2))))
        out.append(roots)
    return out


def summ(x, w=None):
    x = np.asarray(x)
    w = np.ones(len(x)) if w is None else np.asarray(w) / np.sum(w)
    o = np.argsort(x)
    c = np.cumsum(w[o]) / np.sum(w)
    q = lambda p: float(x[o][np.searchsorted(c, p)])
    return dict(med=q(0.5), lo68=q(0.16), hi68=q(0.84), lo95=q(0.025), hi95=q(0.975))


res = {}
plx0, mks0 = draws(1)
res['primary_single'] = dict(
    plx_corr_mas=float(PLX6 - 0.250 - BIAS), M_Ks=float(KS + 5 * np.log10((PLX6 - 0.25 - BIAS) / 100)),
    M_G=float(G_APP + 5 * np.log10((PLX6 - 0.25 - BIAS) / 100)),
    M1_mann=float(mann_mass(KS + 5 * np.log10((PLX6 - 0.25 - BIAS) / 100))),
    M1_mann_with_6p_plx=float(mann_mass(KS + 5 * np.log10(PLX6 / 100))),
    single_star_expected_at_this_MKs=dict(zip(['M_G', 'BP_RP'], [float(v) for v in
                                              (phot(KS + 5 * np.log10((PLX6 - 0.25 - BIAS) / 100))[0],
                                               np.interp(KS + 5 * np.log10((PLX6 - 0.25 - BIAS) / 100), TAB[:, 0], TAB[:, 2]))])),
    single_star_expected_at_this_BP_RP=dict(M_Ks=float(np.interp(BP_RP, TAB[:, 2], TAB[:, 0])),
                                            M_G=float(np.interp(BP_RP, TAB[:, 2], TAB[:, 1])),
                                            mass_mann=float(mann_mass(np.interp(BP_RP, TAB[:, 2], TAB[:, 0])))))
print(json.dumps(res['primary_single'], indent=1))

for name, s in S.items():
    n = len(s['P'])
    plx, mks_app = draws(n)
    plx = plx + s['dplx']                                               # correction d'orbite du 6p (≈ -0,25 mas)
    mks = mks_app + 5 * np.log10(plx / 100)
    M1 = mann_mass(mks) * (1 + rng.normal(0, 0.022, n))                 # dispersion intrinsèque de Mann 2019 + marge
    alpha = s['a0'] / plx                                               # UA
    M2 = m2_dark(alpha, s['P'], M1)
    # le compagnon de > 0,075 M☉ émet un peu : M1 recalculée sur le flux Ks restant, une itération suffit
    mk2 = mks_of_mass(M2)
    f2 = flux(np.where(mk2 <= 10.5, mk2, np.nan))
    M1b = mann_mass(-2.5 * np.log10(np.maximum(10 ** (-0.4 * mks) - f2, 1e-12))) * (M1 / mann_mass(mks))
    M2 = m2_dark(alpha, s['P'], M1b)
    a = ((M1b + M2) * s['P'] ** 2) ** (1 / 3)
    sin_i = np.sin(np.radians(s['inc']))
    K1 = 2 * np.pi * alpha * sin_i / (s['P'] * np.sqrt(1 - s['e'] ** 2)) * 4.740470
    priors = {'native': None, 'iso_a0_uniform': s['w_iso'], 'native_e_le_0p95': (s['e'] <= 0.95).astype(float)}
    res[name] = {}
    for pn, w in priors.items():
        ww = np.ones(n) if w is None else w
        if not np.any(ww > 0):
            continue
        ess = float(ww.sum() ** 2 / np.sum(ww ** 2))
        res[name][pn] = dict(
            ess=ess, e=summ(s['e'], ww), a0_mas=summ(s['a0'], ww), M1=summ(M1b, ww), M2_Msun=summ(M2, ww),
            M2_MJup=summ(M2 / MJ, ww), a_AU=summ(a, ww), periastron_AU=summ(a * (1 - s['e']), ww),
            K1_kms_dark=summ(K1, ww),
            P_M2_lt_80MJ=float(np.sum(ww * (M2 / MJ < 80)) / ww.sum()),
            P_M2_lt_0p075=float(np.sum(ww * (M2 < 0.075)) / ww.sum()),
            P_M2_lt_0p070=float(np.sum(ww * (M2 < 0.070)) / ww.sum()),
            P_M2_lt_13MJ=float(np.sum(ww * (M2 / MJ < 13)) / ww.sum()))
    print(name, json.dumps(res[name]['native'], indent=1))

# solutions à compagnon lumineux sur un sous-échantillon MCMC s_tr
s = S['mcmc_s_tr']
idx = rng.choice(len(s['P']), 1500, replace=False)
plx, mks_app = draws(len(idx))
plx = plx + s['dplx'][idx]
mks = mks_app + 5 * np.log10(plx / 100)
roots = luminous_roots(s['a0'][idx] / plx, s['P'][idx], mks)
nroots = np.array([len(r) for r in roots])
hi = [max(r, key=lambda x: x[1]) for r in roots if len(r) > 1]       # branche lumineuse (M2 le plus grand)
lo = [min(r, key=lambda x: x[1]) for r in roots if len(r)]
MG_obs = G_APP + 5 * np.log10((PLX6 - 0.25 - BIAS) / 100)
res['luminous_branch'] = dict(
    note='deux naines MS (Mann 2019 + séquence Mamajek) : flux Ks total observé et a0 = a (B - β_G) ; '
         'la branche à grand M2 n existe que si a0 est assez petit (B - β_G culmine vers 0,17)',
    frac_samples_with_luminous_root=float(np.mean(nroots > 1)),
    M2_luminous=summ([x[1] for x in hi]) if hi else None, M1_luminous=summ([x[0] for x in hi]) if hi else None,
    q_luminous=summ([x[1] / x[0] for x in hi]) if hi else None,
    pred_MG_luminous=summ([x[2] for x in hi]) if hi else None, pred_BPRP_luminous=summ([x[3] for x in hi]) if hi else None,
    M2_faint=summ([x[1] for x in lo]), pred_MG_faint=summ([x[2] for x in lo]), pred_BPRP_faint=summ([x[3] for x in lo]),
    observed=dict(M_G=float(MG_obs), BP_RP=BP_RP))
print(json.dumps(res['luminous_branch'], indent=1))

# solution de la chasse (e = 0,831, a0 = 2,40) et meilleur ajustement de ce dossier, pour mémoire
for tag, a0, P in (('hunt_e0.83_a2.40', 2.3988, 1067.85), ('best_e0.754_a2.19', 2.1936, 1071.53)):
    plx = PLX6 - 0.25 - BIAS
    m1 = mann_mass(KS + 5 * np.log10(plx / 100))
    res[tag] = dict(M2_MJup=float(m2_dark(np.array([a0 / plx]), np.array([P / 365.25]), np.array([m1]))[0] / MJ))
json.dump(res, open(os.path.join(OUT, 'mass.json'), 'w'), indent=1, ensure_ascii=False)
print(res['hunt_e0.83_a2.40'], res['best_e0.754_a2.19'])
