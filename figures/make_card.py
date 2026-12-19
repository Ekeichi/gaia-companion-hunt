#!/usr/bin/env python3
"""Carte 16:9 (anglais) pour les réseaux : orbite de Gaia BH3 ajustée par notre code
aux mesures d'époque, et entonnoir de la piste A sur les orbites publiées de DR4."""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'step1-2_gaia_bh3'))
sys.path.insert(0, os.path.join(HERE, '..', 'step3_dr4'))
import bh3_fitter as B  # noqa: E402
from paths import BH3 as REPO  # noqa: E402

SURF, INK, INK2, GRID = '#191919', '#efefef', '#9c9c9c', '#383838'
BLUE, ORANGE, GOOD, BAD = '#338ced', '#e76624', '#0aac23', '#dc3c3d'

# ── BH3 : meilleur ajustement astrométrique (step2a) et mesures 1D le long du balayage
P, e, M0, _ = np.load(os.path.join(HERE, '..', 'step1-2_gaia_bh3', 'astro_best.npy'))
df, _ = B.load_astrometry(f'{REPO}/epochast.dat')
par, _, chi2, res, X, Y = B.fit_astro_linear(df, P, e, M0)
ra_m = par['B'] * X + par['G'] * Y            # décalage en alpha* (mas) : coefficient de sin psi
de_m = par['A'] * X + par['F'] * Y            # décalage en delta (mas) : coefficient de cos psi
s, c = df.sinpsi.values, df.cospsi.values
ra_d, de_d = ra_m + res * s, de_m + res * c   # chaque mesure ne contraint que la direction de balayage
tt = np.linspace(0, P, 2000)
Xf, Yf = B.orbit_xy(P, e, M0, tt)
ra_f, de_f = par['B'] * Xf + par['G'] * Yf, par['A'] * Xf + par['F'] * Yf
span = max(np.ptp(ra_f), np.ptp(de_f))         # mas
coin_km = 0.02325 / (span / 1e3 / 206265) / 1e3

# ── piste A : comptes réels (step4_nss/shortlist.py et premier tri)
stages = [('All two-body solutions', 5_901_111), ('Astrometric orbits', 3_664_586),
          ('Pass validation cuts', 2_423_594), ('Dark & heavier than its star\n(> 1.4 M☉, well-sampled orbit)', 1_204),
          ('Above 3 M☉', 6)]

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRID})
fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=SURF)
fig.text(0.04, 0.925, 'Hunting dark companions in Gaia DR4', fontsize=34, weight='bold')
fig.text(0.04, 0.875, 'Weekend project · one human, a team of AI agents (Claude), €10 of cloud compute',
         fontsize=18, color=INK2)

# panneau gauche : orbite
ax = fig.add_axes([0.05, 0.12, 0.40, 0.66], facecolor=SURF)
ax.plot(ra_f, de_f, color=BLUE, lw=2, zorder=2, label='best-fit orbit (our code)')
ax.scatter(ra_d, de_d, s=64, color=BLUE, edgecolor=SURF, linewidth=2, zorder=3,
           label=f'{len(df)} Gaia measurements')
ax.plot(0, 0, marker='+', ms=18, mew=3, color=ORANGE, zorder=4)
ax.annotate('centre of mass\n(the black hole stays\nwithin ~1 mas of it)', (0, 0), (-5, -7.5), fontsize=13,
            color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=1))
ax.set_aspect('equal')
ax.invert_xaxis()                                  # est à gauche, convention du ciel
ax.set_xlabel('Δα* (mas)', fontsize=15)
ax.set_ylabel('Δδ (mas)', fontsize=15)
ax.tick_params(labelsize=13)
ax.grid(color=GRID, lw=0.8)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title('Gaia BH3: a star orbiting a 33 M☉ black hole', loc='left', fontsize=20, weight='bold', pad=34)
ax.text(0, 1.035, f'Our independent fit to Gaia epoch astrometry · P = {P / 365.25:.1f} yr, e = {e:.2f}',
        transform=ax.transAxes, fontsize=14, color=INK2)
ax.legend(loc='lower right', frameon=False, fontsize=12.5, labelcolor=INK, borderaxespad=0.2)
ax.text(0.02, 0.98, f'The whole orbit spans {span:.0f} mas:\na €1 coin seen from {coin_km:.0f} km', va='top',
        transform=ax.transAxes, fontsize=13, color=INK2)

# panneau droit : entonnoir (échelle log)
bx = fig.add_axes([0.62, 0.30, 0.34, 0.48], facecolor=SURF)
y = np.arange(len(stages))[::-1]
vals = [v for _, v in stages]
bx.barh(y, vals, height=0.62, color=[BLUE] * 4 + [ORANGE], edgecolor=SURF, linewidth=2)
bx.set_xscale('log')
bx.set_xlim(1, 1.2e8)
bx.set_yticks(y, [n for n, _ in stages], fontsize=13.5, color=INK)
for yi, v in zip(y, vals):
    bx.text(v * 1.4, yi, f'{v:,}', va='center', fontsize=15, weight='bold', color=INK)
bx.tick_params(axis='x', labelsize=12)
bx.set_xlabel('number of systems (log scale)', fontsize=13)
bx.grid(axis='x', color=GRID, lw=0.8)
bx.set_axisbelow(True)
for sp in bx.spines.values():
    sp.set_visible(False)
bx.tick_params(axis='y', length=0)
bx.set_title('Screening every orbit ESA published', loc='left', fontsize=20, weight='bold', pad=34)
bx.text(0, 1.035, 'Gaia DR4 catalogue, searched for invisible heavy companions',
        transform=bx.transAxes, fontsize=14, color=INK2)

fig.text(0.62, 0.208, '✓', fontsize=20, color=GOOD, weight='bold')
fig.text(0.645, 0.190, '2 of the 6 are the known black holes\nGaia BH1 and BH2: sanity check passed',
         fontsize=13.5, color=INK)
fig.text(0.62, 0.118, '✗', fontsize=20, color=BAD, weight='bold')
fig.text(0.645, 0.100, '4 vetted by AI agents: evolved stars with bright\ncompanions or bad mass estimates, no black hole',
         fontsize=13.5, color=INK)
fig.text(0.04, 0.025, 'Next: our own orbit search on raw Gaia epoch data (15,000 stars). Candidates stay candidates '
         'until fully vetted.\nData: ESA/Gaia DR4; BH3 epoch astrometry: Gaia Collaboration, Panuzzo et al. 2024',
         fontsize=11.5, color=INK2)

out = os.path.join(HERE, 'gaia_hunt_card.png')
fig.savefig(out, facecolor=SURF)
print(out, f'chi2/dof = {chi2 / (len(df) - 9):.3f}, span {span:.1f} mas, coin {coin_km:.0f} km')
