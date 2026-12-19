#!/usr/bin/env python3
"""Contre-vérification indépendante de la branche lumineuse : séquence principale EMPIRIQUE (médianes glissantes de
DR3 x 2MASS, ϖ > 25 mas, RUWE < 1,2 : skeptic/ridge.csv ; M_G, M_RP, BP-RP en fonction de M_Ks) au lieu de Mamajek,
masses Mann 2019 (n=5). Pour chaque a0, cherche q tel que flux Ks total = observé et a0 = a (B - beta_G)."""
import numpy as np, pandas as pd, os
H = os.path.dirname(os.path.abspath(__file__))
c = pd.read_csv(os.path.join(H, 'ridge.csv'))
c = c[(c.ph_qual.str[2] == 'A')]
mk_c, g_c, rp_c, br_c = [], [], [], []
for lo in np.arange(5.0, 10.0, 0.1):
    s = c[(c.mks >= lo) & (c.mks < lo + 0.2)]
    if len(s) > 15:
        mk_c.append(np.median(s.mks)); g_c.append(np.median(s.mg)); rp_c.append(np.median(s.mrp)); br_c.append(np.median(s.bp_rp))
mk_c, g_c, rp_c, br_c = map(np.array, (mk_c, g_c, rp_c, br_c))
o = np.argsort(mk_c); mk_c, g_c, rp_c, br_c = mk_c[o], g_c[o], rp_c[o], br_c[o]
print('ridge M_Ks', mk_c.min().round(2), '-', mk_c.max().round(2), ' n stars', len(c))
def mann(mk):  # Mann+2019 n=5, sans [Fe/H]
    x = mk - 7.5; a = [-0.642, -0.208, -8.43e-4, 7.87e-3, 1.42e-4, -2.13e-4]
    return 10 ** sum(ai * x ** i for i, ai in enumerate(a))
assert abs(mann(6.59) - 0.347) < 0.002
mgrid = np.linspace(4.6, 10.5, 3000); mass_grid = mann(mgrid)
mk_of_m = lambda m: np.interp(m, mass_grid[::-1], mgrid[::-1])
G = lambda mk: np.interp(mk, mk_c, g_c, right=np.nan); RP = lambda mk: np.interp(mk, mk_c, rp_c, right=np.nan)
BR = lambda mk: np.interp(mk, mk_c, br_c, right=np.nan)
fl = lambda m: np.nan_to_num(10 ** (-0.4 * m))
add = lambda x, y: -2.5 * np.log10(fl(x) + fl(y))
PLX, KS, P = 12.198, 11.160, 1071.5 / 365.25
MKS = KS + 5 * np.log10(PLX / 100)
print(f'M_Ks tot = {MKS:.3f}; étoile seule (ridge) : M_G {G(MKS):.2f}, BP-RP {BR(MKS):.3f}   observé 10.41, 2.864')
# offset observé par rapport à la ridge à BP-RP fixe
print(f'ridge à BP-RP=2.864 : M_Ks {np.interp(2.864, br_c, mk_c):.2f}, M_G {np.interp(2.864, br_c, g_c):.2f}')
for a0 in (1.84, 2.19, 2.40, 2.85, 3.5, 4.8):
    rows = []
    for qq in np.linspace(0.05, 1.0, 400):
        m1s = np.linspace(0.12, 0.40, 2000); m2s = qq * m1s
        k1, k2 = mk_of_m(m1s), mk_of_m(m2s)
        lum = m2s > 0.085
        tot = -2.5 * np.log10(fl(k1) + np.where(lum, fl(k2), 0))
        i = np.argmin(abs(tot - MKS))
        if abs(tot[i] - MKS) > 0.005: continue
        m1, m2 = m1s[i], m2s[i]
        g1, r1 = G(k1[i]), RP(k1[i]); b1 = r1 + BR(k1[i])
        g2, r2 = (G(k2[i]), RP(k2[i])) if lum[i] else (np.nan, np.nan); b2 = r2 + BR(k2[i]) if lum[i] else np.nan
        beta = fl(g2) / (fl(g1) + fl(g2))
        a = ((m1 + m2) * P ** 2) ** (1 / 3) * PLX
        rows.append((qq, m1, m2, a * (m2 / (m1 + m2) - beta), add(g1, g2), add(b1, b2) - add(r1, r2), beta, a))
    r = np.array(rows); d = r[:, 3] - a0
    k = np.flatnonzero(np.sign(d[:-1]) != np.sign(d[1:]))
    sol = ' | '.join(f'q={r[j,0]:.2f} M1={r[j,1]:.3f} M2={r[j,2]:.3f} -> MG={r[j,4]:.2f} BPRP={r[j,5]:.2f} beta={r[j,6]:.2f} a={r[j,7]:.1f}mas' for j in k)
    lm = r[r[:, 2] > 0.085]
    print(f'a0={a0:.2f}: a0 max (compagnon MS lumineux)={lm[:,3].max():.2f} à q={lm[np.argmax(lm[:,3]),0]:.2f}\n   {sol}')
