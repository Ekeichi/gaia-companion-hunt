"""(2b) Gaia DR4 neighbours within 150": TESS magnitude (Stassun+2019 colour relation) and the intrinsic eclipse depth each
would need to produce the observed primary (0.710 %) and secondary (0.409 %) depths in a blend of target + that neighbour only, with ALL its flux
falls in the aperture (best case for the neighbour). >100 % = impossible.
usage: neighbors.py -> neighbors.csv"""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from common import D
HERE = __file__.rsplit('/', 1)[0]
k = json.load(open(f'{HERE}/ephem.json'))['template']
nb = pd.read_csv(f'{D}/nb/gaiadr4.gaia_source.csv')
c = (nb.phot_bp_mean_mag - nb.phot_rp_mean_mag).fillna(1.0)          # missing colour -> 1.0 (shortcut: only faint sources lack BP/RP)
nb['Tmag'] = nb.phot_g_mean_mag - 0.00522555 * c**3 + 0.0891337 * c**2 - 0.633923 * c + 0.0324473
tt = nb.Tmag[0]
nb['flux_ratio'] = 10 ** (-0.4 * (nb.Tmag - tt))
nb['need_prim_pct'] = 100 * k['d1'] * (1 + nb.flux_ratio) / nb.flux_ratio
nb['need_sec_pct'] = 100 * k['d2'] * (1 + nb.flux_ratio) / nb.flux_ratio
out = nb[nb.sep < 150][['source_id', 'sep', 'phot_g_mean_mag', 'Tmag', 'parallax', 'flux_ratio', 'need_prim_pct', 'need_sec_pct']]
out.to_csv(f'{HERE}/neighbors.csv', index=False, float_format='%.4g')
print(f'target T={tt:.2f}; {len(out)-1} neighbours < 150", {np.sum(out.sep < 120)-1} within 2\'; total neighbour flux = {out.flux_ratio[1:].sum()*100:.2f} % of target')
print(out.head(12).to_string(index=False, float_format=lambda x: f'{x:.4g}'))
print('minimum required depth among neighbours: primary %.0f %%, secondary %.0f %%' % (out.need_prim_pct[1:].min(), out.need_sec_pct[1:].min()))
