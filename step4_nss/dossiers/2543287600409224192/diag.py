#!/usr/bin/env python3
"""Diagnostics par transit : résidus moyennés par transit vs modèle (dégénérescence e-a0),
χ² par transit après l'orbite, et transits qui portent le signal.

  cd step3_dr4 && JAX_PLATFORMS=cpu python ../step4_nss/dossiers/2543287600409224192/diag.py
  -> diag_transits.csv, diag.png, diag.json
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'step3_dr4'))
import dr4lib as D  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

SID, DAY = 2543287600409224192, 365.25
OUT = os.path.dirname(os.path.abspath(__file__))
best = json.load(open(os.path.join(OUT, 'fit_results.json')))['best']
d = D.residuals(SID)
t, psi, r, sig, X, K = (d[k] for k in ('t', 'psi', 'r', 'sig', 'X', 'K'))
w = 1 / sig ** 2
o = np.argsort(t)
lab = np.empty(len(t), int)
lab[o] = np.cumsum(np.r_[0, np.diff(t[o]) * DAY * 86400 > 60])
W = np.bincount(lab, w)
tb, pb_, rb = (np.bincount(lab, x * w) / W for x in (t, psi, r))
eb = 1 / np.sqrt(W)


def model(P_d, e, M0):
    E = D.project(D.orbit_cols(P_d / DAY, e, M0, t, psi), X, K)
    c, p = D._wls(E, r, w)
    return c, E @ p, p


def best_at_e(e):
    f = lambda q: model(np.exp(q[0]), e, q[1])[0]
    s = minimize(f, [np.log(best['P_d']), best['M0']], method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-6))
    c, m, p = model(np.exp(s.x[0]), e, s.x[1])
    return c, m, p, np.exp(s.x[0])


s_tr = best['s_tr']
rows, curves = [], {}
for e in (0.6, best['e'], 0.9, 0.97):
    c, m, p, P = best_at_e(e)
    curves[round(e, 3)] = (np.bincount(lab, m * w) / W, c, D.a0_from_AG(*p), P)
m_best = curves[round(best['e'], 3)][0]
res_b = rb - m_best
chi_tr = W * res_b ** 2                         # χ² du transit moyenné après l'orbite
chi_null = W * rb ** 2
np.savetxt(os.path.join(OUT, 'diag_transits.csv'),
           np.column_stack([tb + 2017.5, np.degrees(pb_), rb, eb, m_best, chi_null, chi_tr, np.bincount(lab)]),
           delimiter=',', header='year,psi_deg,res_mean_mas,err_mas,model_best_mas,chi2_null_tr,chi2_after_tr,n_ccd',
           fmt='%.5f', comments='')
srt = np.sort(chi_tr)[::-1]
out = dict(
    chi2_after_transit_total=float(chi_tr.sum()), n_transits=len(tb),
    top5_transit_chi2_after=[float(x) for x in srt[:5]],
    frac_chi2_after_in_top5=float(srt[:5].sum() / chi_tr.sum()),
    s_tr_without_top3=float((chi_tr.sum() - srt[:3].sum()) / (len(tb) - 3 - 13)),
    by_e={str(k): dict(chi2=float(v[1]), dchi2_vs_best=float(v[1] - curves[round(best['e'], 3)][1]),
                       dchi2_over_s_tr=float((v[1] - curves[round(best['e'], 3)][1]) / s_tr), a0=float(v[2]), P_d=float(v[3]))
          for k, v in curves.items()})
json.dump(out, open(os.path.join(OUT, 'diag.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))

fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
ax[0].errorbar(tb + 2017.5, rb, eb * np.sqrt(s_tr), fmt='o', ms=3, color='k', label='résidus 6p moyennés par transit (err × √s_tr)')
for (k, v), c in zip(curves.items(), ('C0', 'C1', 'C2', 'C3')):
    ax[0].plot(tb + 2017.5, v[0], 's', ms=4, mfc='none', color=c, label=f'e = {k} : a0 = {v[2]:.2f} mas, Δχ² = {v[1] - curves[round(best["e"], 3)][1]:.0f}')
P_yr = best['P_d'] / DAY
for k in range(-2, 3):
    ax[0].axvline(2017.5 + best['Tp_yr_rel_2017p5'] + k * P_yr, color='gray', ls=':')
ax[0].set_ylabel('AL (mas)')
ax[0].legend(fontsize=7)
ax[1].plot(tb + 2017.5, res_b / eb, 'o', ms=3, color='k')
ax[1].set_ylabel('résidu / σ')
ax[1].set_xlabel('année')
ax[0].set_xlim(2014.8, 2020.2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'diag.png'), dpi=110)
