#!/usr/bin/env python3
"""DR3 acceleration (Acceleration7) and DR3 parallaxes predicted by the orbit, with the orbit uncertainty
(500 draws from the s_tr MCMC). Same model as fit.py §8: unprojected orbit at the DR4 epochs in the DR3 window,
fitted with 5p (+ ½ g t², epoch 2016.0), weights 1/σ².

  cd step3_dr4 && JAX_PLATFORMS=cpu python ../step4_nss/dossiers/2543287600409224192/dr3_pred.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'step3_dr4'))
import dr4lib as D  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
SID, DAY = 2543287600409224192, 365.25
d = D.residuals(SID)
t, psi, sig, X = d['t'], d['psi'], d['sig'], d['X']
w = 1 / sig ** 2
sp, cp = np.sin(psi), np.cos(psi)
m3 = t <= 2017.405 - 2017.5
tt = t + 1.5
B5 = np.column_stack([sp, cp, X[:, 2], tt * sp, tt * cp])
B7 = np.column_stack([B5, 0.5 * tt ** 2 * sp, 0.5 * tt ** 2 * cp])
z = np.load(os.path.join(OUT, 'mcmc_s_tr.npz'))
idx = np.random.default_rng(3).choice(len(z['e']), 500, replace=False)
pred = []
for i in idx:
    Xs, Ys = D.kepler_xy(np.exp(z['lnP'][i]) / DAY, z['e'][i], z['M0'][i], t)
    Bc, Gc, Ac, Fc = z['coeffs'][i]
    al = (Bc * Xs + Gc * Ys) * sp + (Ac * Xs + Fc * Ys) * cp
    sw = np.sqrt(w[m3])
    p7 = np.linalg.lstsq(B7[m3] * sw[:, None], al[m3] * sw, rcond=None)[0]
    p5 = np.linalg.lstsq(B5[m3] * sw[:, None], al[m3] * sw, rcond=None)[0]
    p6 = np.linalg.lstsq(X * np.sqrt(w)[:, None], al * np.sqrt(w), rcond=None)[0]
    pred.append([p7[5], p7[6], p7[2] - p6[2], p5[2] - p6[2], z['e'][i]])
pred = np.array(pred)
obs = np.array([-1.0765, 3.2149]), np.array([0.1749, 0.0788])
q = lambda x: [round(float(v), 3) for v in np.percentile(x, [2.5, 16, 50, 84, 97.5])]
ang = np.degrees(np.arctan2(pred[:, 0], pred[:, 1]))
out = dict(accel_ra_pred=q(pred[:, 0]), accel_dec_pred=q(pred[:, 1]), accel_obs=dict(ra=[-1.0765, 0.1749], dec=[3.2149, 0.0788]),
           pa_pred_deg=q(ang), pa_obs_deg=round(float(np.degrees(np.arctan2(-1.0765, 3.2149))), 1),
           mod_pred=q(np.hypot(pred[:, 0], pred[:, 1])), mod_obs=round(float(np.hypot(-1.0765, 3.2149)), 3),
           # parallax differences relative to the DR4 6p (common reference, independent of the zero point)
           dplx_dr3acc_minus_dr4_6p_pred=q(pred[:, 2]), dplx_dr3acc_minus_dr4_6p_obs=round(12.117184 - 12.386168, 3),
           dplx_dr3_5p_minus_dr4_6p_pred=q(pred[:, 3]), dplx_dr3_5p_minus_dr4_6p_obs=round(12.581689 - 12.386168, 3),
           corr_e_accel_dec=float(np.corrcoef(pred[:, 4], pred[:, 1])[0, 1]),
           note='DR3 ½ g t²; DR3 has different calibrations and its parallax zero point differs by ~0.02-0.04 mas')
json.dump(out, open(os.path.join(OUT, 'dr3_pred.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
