#!/usr/bin/env python3
"""DR4 epoch photometry: variability, flares, and the VIM test (photocentre that follows the brightness:
AL = (ΔF/F)(bα sinψ + bδ cosψ), 2 parameters) compared with the orbit.

  cd step3_dr4 && JAX_PLATFORMS=cpu python ../step4_nss/dossiers/2543287600409224192/phot_vim.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'step3_dr4'))
import dr4lib as D  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
SID, DAY = 2543287600409224192, 365.25
ph = pd.read_parquet(os.path.join(OUT, 'epochs/phot.parquet'))
ph = ph[np.isfinite(ph.g_mag)].sort_values('g_obs_time')
tp = (ph.g_obs_time.to_numpy() - 7.5 * DAY) / DAY            # years since J2017.5 (g_obs_time: days since J2010.0)
g = ph.g_mag.to_numpy()
gf = ph.g_flux.to_numpy()

tr = pd.read_csv(os.path.join(OUT, 'diag_transits.csv'))
ta = tr.year.to_numpy() - 2017.5
j = np.array([np.argmin(np.abs(tp - x)) for x in ta])
ok = np.abs(tp[j] - ta) * DAY < 0.02                          # same transit (< 30 min)
dF = gf[j] / np.median(gf) - 1

d = D.residuals(SID)
t, psi, r, sig, X, K = (d[k] for k in ('t', 'psi', 'r', 'sig', 'X', 'K'))
w = 1 / sig ** 2
o = np.argsort(t)
lab = np.empty(len(t), int)
lab[o] = np.cumsum(np.r_[0, np.diff(t[o]) * DAY * 86400 > 60])
keep = ok[lab]                                                # CCDs of the matched transits
dFc = dF[lab]
E = D.project(np.column_stack([dFc * np.sin(psi), dFc * np.cos(psi)]) * keep[:, None], X, K)
c0 = float(np.sum(w * r * r))
cv, pv = D._wls(E, r, w)
best = json.load(open(os.path.join(OUT, 'fit_results.json')))['best']
out = dict(n_phot=len(g), g_median=float(np.median(g)), g_std=float(np.std(g)), g_mad=float(1.4826 * np.median(np.abs(g - np.median(g)))),
           g_min=float(g.min()), g_max=float(g.max()), n_brighter_0p05=int(np.sum(g < np.median(g) - 0.05)),
           matched_transits=int(ok.sum()), of=len(ta),
           corr_res6p_vs_dF=float(np.corrcoef(tr.res_mean_mas[ok], dF[ok])[0, 1]),
           vim_dchi2=float(c0 - cv), vim_b_mas=[float(x) for x in pv], orbit_dchi2=best['dchi2'],
           dF_at_top_transits=[dict(year=round(float(tr.year[k]), 3), dF=round(float(dF[k]), 4), chi2_after=round(float(tr.chi2_after_tr[k]), 1))
                               for k in np.argsort(-tr.chi2_after_tr.to_numpy())[:3] if ok[k]])
json.dump(out, open(os.path.join(OUT, 'phot_vim.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
