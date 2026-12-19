#!/usr/bin/env python3
"""Écart vertical au ridge empirique (DR3 x 2MASS, ϖ>25, RUWE<1,2) à couleur fixe, et position couleur-couleur :
observé, branche sombre (étoile seule M_Ks 6,59) et branche lumineuse (q~0,73, sortie de lum_check.py)."""
import numpy as np, pandas as pd, os, json
H = os.path.dirname(os.path.abspath(__file__))
c = pd.read_csv(os.path.join(H, 'ridge.csv')); c = c[c.ph_qual.str[2] == 'A']
br = np.arange(2.3, 3.6, 0.05)
mg_at = np.array([np.median(c[(abs(c.bp_rp - b) < 0.04)].mg) for b in br])
gk_at = np.array([np.median(c[(abs(c.bp_rp - b) < 0.04)].mg - c[(abs(c.bp_rp - b) < 0.04)].mks) for b in br])
s = c[abs(c.bp_rp - 2.864) < 0.04]; dmg = s.mg - np.interp(s.bp_rp, br, mg_at)
pts = {'observe_DR3': (2.858, 14.9545 + 5 * np.log10(12.198 / 100)), 'sombre': (2.516, 10.11), 'lumineux_q0.73': (2.75, 10.29)}
out = {k: dict(bp_rp=b, MG=round(m, 3), dMG_vs_ridge=round(float(m - np.interp(b, br, mg_at)), 3)) for k, (b, m) in pts.items()}
out['ridge_MG_at_2.864'] = round(float(np.interp(2.864, br, mg_at)), 3)
out['scatter_dMG_at_2.864_pct16_50_84'] = np.percentile(dmg, [16, 50, 84]).round(3).tolist()
out['frac_brighter_than_target'] = float(np.mean(dmg < out['observe_DR3']['dMG_vs_ridge']))
out['G_minus_Ks_target'] = round(14.983 - 11.160, 3); out['G_minus_Ks_ridge_at_2.864'] = round(float(np.interp(2.864, br, gk_at)), 3)
out['twin_binary_offset_mag'] = 0.753
json.dump(out, open(os.path.join(H, 'cmd_offsets.json'), 'w'), indent=1); print(json.dumps(out, indent=1))
