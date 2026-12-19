#!/usr/bin/env python3
"""À M_Ks fixé (6,59 ± 0,05), quelle couleur BP-RP ont les étoiles proches de DR3 x 2MASS (tap/ref_ks.csv) ?
Une étoile seule de M_Ks 6,59 aussi rouge que la cible (2,86) est-elle courante ?"""
import json, os
import numpy as np, pandas as pd
OUT = os.path.dirname(os.path.abspath(__file__))
c = pd.read_csv(os.path.join(OUT, 'tap/ref_ks.csv'))
c = c[(c.ph_qual.str[2] == 'A') & (c.source_id != 2543287600409224192)]
MKS, BPRP = 6.592, 2.864
out = {}
for tag, m in (('ruwe_lt_1p2', c.ruwe < 1.2), ('ruwe_lt_1p2_ipdh_lt_0p1', (c.ruwe < 1.2) & (c.ipdh < 0.1)), ('all', c.ruwe > 0)):
    s = c[m & (np.abs(c.mks - MKS) < 0.05)]
    out[tag] = dict(n=len(s), bprp_pct_2p5_16_50_84_97p5=np.percentile(s.bp_rp, [2.5, 16, 50, 84, 97.5]).round(3).tolist(),
                    frac_as_red_as_target=float(np.mean(s.bp_rp >= BPRP)), n_as_red=int(np.sum(s.bp_rp >= BPRP)))
json.dump(out, open(os.path.join(OUT, 'cmd_ks.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
