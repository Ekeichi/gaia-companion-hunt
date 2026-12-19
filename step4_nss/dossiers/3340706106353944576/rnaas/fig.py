"""Figure of the RNAAS note: (a) TESS light curve folded on the inner EB ephemeris, (b) eclipse O-C vs the
light-travel time predicted by the Gaia DR4 outer orbit. Reuses the dynamics code; run from anywhere."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); DYN = os.path.join(HERE, '..', 'dynamique')
sys.path.insert(0, DYN); os.chdir(DYN)
from common import ltte_eb, lightcurves
from ltte_fit import select, noise_scale, model

pl = json.load(open('ltte_results.json'))['baseline']['ltte']['p']
T0, P, A = pl[0], pl[1], pl[3]
C1, C2, INK, INK2 = '#257de0', '#f47230', '#191919', '#666666'
year = lambda btjd: 2000 + (np.asarray(btjd) + 2457000 - 2451545) / 365.25

plt.rcParams.update({'font.size': 12, 'axes.labelsize': 13})
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 1.35]))

# (a) SPOC S71+S72, light-time corrected, divided by a one-period running median (giant variability)
lc = lightcurves()
t = np.concatenate([lc['S71'][0], lc['S72'][0]]); f = np.concatenate([lc['S71'][1], lc['S72'][1]])
o = np.argsort(t); t, f = t[o], f[o]
trend = np.array([np.median(f[np.abs(t - x) < P / 2]) for x in t])
ph = ((t - ltte_eb(t, A) - T0) / P + 0.25) % 1 - 0.25
y = (f / trend - 1) * 1e3
a.plot(ph, y, '.', ms=1, color=INK2, alpha=0.25, rasterized=True)
edges = np.linspace(-0.25, 0.75, 201); mid = (edges[1:] + edges[:-1]) / 2
bm = [np.median(y[(ph >= l) & (ph < r)]) for l, r in zip(edges[:-1], edges[1:])]
a.plot(mid, bm, '-', color=INK, lw=1.5)
a.set(xlim=(-0.25, 0.75), ylim=(-9, 3), xlabel=f'Phase (P = {P:.6f} d)', ylabel='Relative flux − 1 (ppt)')
a.text(0.02, 0.04, 'TESS S71+S72', transform=a.transAxes, color=INK2, fontsize=11)
a.set_title('(a) Inner eclipsing binary', loc='left', fontsize=13, color=INK)

# (b) individual eclipse times and per-TESS-orbit means against the Gaia-orbit light-time curve
d = select(); err = noise_scale(d)
oc = (d.tmin - model(pl[:3] + [0.0], d, 'ltte')).values * 1440
tt = np.linspace(1300, 4300, 3000)
b.plot(year(tt), ltte_eb(tt, A) * 1440, '-', color=INK, lw=1.5, zorder=3,
       label=f'Light-time delay, Gaia DR4 orbit (A = {A:.3f})')
for kind, c, lab in (('pri', C1, 'Primary eclipses'), ('sec', C2, 'Secondary eclipses')):
    m = (d.kind == kind).values
    b.errorbar(year(d.tmin[m]), oc[m], err[m] * 1440, fmt='o', ms=3, color=c, alpha=0.35, lw=0.8, label=lab)
grp = np.floor((d.tmin - 1468) / 13.0).values
for k in np.unique(grp):
    m = grp == k; w = 1 / err[m] ** 2
    b.errorbar(year(np.average(d.tmin[m], weights=w)), np.average(oc[m], weights=w), 1440 / np.sqrt(w.sum()),
               fmt='D', ms=5, color=INK, mec='white', mew=0.8, zorder=5)
b.axvspan(year(3991.5 - 4.1), year(3991.5 + 4.1), color=INK2, alpha=0.15, lw=0)
b.text(year(3991.5) - 0.08, 17.5, 'predicted\noccultation', ha='right', va='top', fontsize=10.5, color=INK2)
b.set(xlim=(2018.3, 2026.6), ylim=(-15, 19), xlabel='Year', ylabel='Eclipse O − C (min)')
b.legend(fontsize=10.5, loc='upper left', frameon=False)
b.set_title('(b) Eclipse timing follows the 857-d Gaia orbit', loc='left', fontsize=13, color=INK)

for ax in (a, b):
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=12)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color(INK2)
plt.tight_layout()
for ext in ('pdf', 'png'):
    plt.savefig(os.path.join(HERE, f'fig.{ext}'), dpi=200)
print('A =', round(A, 4), 'N eclipses =', len(d), 'P =', P)
