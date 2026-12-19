"""Figure oc.png: eclipse O-C (binned per TESS orbit) vs the LTTE predicted by the Gaia DR4 orbit, and the conjunction epochs."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import ltte_eb
from ltte_fit import select, noise_scale, model

d = select(); err = noise_scale(d)
pl = json.load(open('ltte_results.json'))['baseline']['ltte']['p']
oc = (d.tmin - model(pl[:3] + [0.0], d, 'ltte')).values * 1440
cj = pd.read_csv('conjunctions.csv'); cj = cj[cj.source == 'joint']
tt = np.linspace(1300, 7400, 6000)
fig, ax = plt.subplots(2, 1, figsize=(12, 7.5), gridspec_kw=dict(height_ratios=[1.4, 1]))
for a in ax:
    a.plot(tt, ltte_eb(tt, pl[3]) * 1440, 'k-', lw=1, label=f'LTTE of the Gaia DR4 orbit, A = M1/M2 = {pl[3]:.3f}')
    for _, r in cj.iterrows():
        a.axvspan(r.t_conj - r.t_conj_sig, r.t_conj + r.t_conj_sig, color='tab:red' if r.kind == 'occ' else 'tab:blue', alpha=0.15, lw=0)
    for kind, mk in (('pri', 'o'), ('sec', 's')):
        m = (d.kind == kind).values
        a.errorbar(d.tmin[m], oc[m], err[m] * 1440, fmt=mk, ms=3, alpha=0.35, label=f'{kind} eclipses (single)')
    b = np.floor((d.tmin - 1468) / 13.0).values
    for k in np.unique(b):
        m = b == k; w = 1 / err[m]**2
        a.errorbar(np.average(d.tmin[m], weights=w), np.average(oc[m], weights=w), 1440 / np.sqrt(w.sum()), fmt='D', color='k', ms=6, zorder=5)
    a.set_ylabel('O - C (min)')
ax[0].set_xlim(1300, 7400); ax[0].set_ylim(-16, 16); ax[0].legend(fontsize=8, loc='lower left')
ax[0].set_title('TIC 436009284: 1.1857-d EB timing vs light-travel time in the 857-d Gaia orbit (red: giant in front; blue: EB in front; +-1 sigma)', fontsize=10)
ax[1].set_xlim(3225, 4070); ax[1].set_ylim(-6, 12); ax[1].set_xlabel('BTJD = BJD - 2457000')
plt.tight_layout(); plt.savefig('oc.png', dpi=90)
