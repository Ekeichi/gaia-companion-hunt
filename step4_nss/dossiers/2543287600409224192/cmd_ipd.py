#!/usr/bin/env python3
"""Position CMD (binarité non résolue de la primaire ?) et ipd_gof_harmonic_amplitude comparés à des étoiles
semblables de DR4 (tap/cmd_ref.csv : ϖ > 8 mas, ϖ/σ > 50, 2,78 < BP-RP < 2,95 ; requête peut-être tronquée)."""
import json, os
import numpy as np, pandas as pd
OUT = os.path.dirname(os.path.abspath(__file__))
c = pd.read_csv(os.path.join(OUT, 'tap/cmd_ref.csv'))
c = c[c.source_id != 2543287600409224192]
MG = 14.982865 + 5 * np.log10(12.386168 / 100)
MGc = 14.982865 + 5 * np.log10((12.144 + 0.062) / 100)     # parallaxe corrigée de l'orbite et du biais
s = c[(np.abs(c.bp_rp - 2.864) < 0.03) & (c.ruwe < 1.2)]
q = np.percentile(s.mg, [5, 16, 50, 84, 95])
lk = c[(np.abs(c.g - 14.98) < 0.5)]
out = dict(n_ref=len(s), MG_6p=MG, MG_corr=MGc, ref_MG_pct_5_16_50_84_95=q.round(3).tolist(),
           dMG_vs_median=float(MGc - q[2]), frac_ref_brighter_than_target=float(np.mean(s.mg < MGc)),
           ipdh_target=1.5943656, ipdhg_target=41,
           ipdh_pct_ruwe_lt_1p4_G14p5_15p5=np.percentile(lk[lk.ruwe < 1.4].ipdh, [50, 90, 99]).round(3).tolist(),
           ipdh_pct_ruwe_gt_2_G14p5_15p5=np.percentile(lk[lk.ruwe > 2].ipdh, [50, 90, 99]).round(3).tolist(),
           ipdh_frac_ruwe_gt_2_above_target=float(np.mean(lk[lk.ruwe > 2].ipdh > 1.594)),
           n_ruwe_gt_2=int((lk.ruwe > 2).sum()),
           ipdhg_pct_ruwe_lt_1p4=np.percentile(lk[lk.ruwe < 1.4].ipdhg, [50, 90, 99]).tolist(),
           ipdhg_pct_ruwe_gt_2=np.percentile(lk[lk.ruwe > 2].ipdhg, [50, 90, 99]).tolist(),
           corr_ipdh_eps_ruwe_gt_2=float(np.corrcoef(lk[lk.ruwe > 2].ipdh, lk[lk.ruwe > 2].eps)[0, 1]))
json.dump(out, open(os.path.join(OUT, 'cmd_ipd.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
