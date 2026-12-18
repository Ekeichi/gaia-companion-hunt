"""Inspect the real ESA DR4 prerelease epoch astrometry."""
import numpy as np
from astropy.table import Table

p = ('/Users/antoine/gaia_hunt/epochalypse/analysis/data/dr4_prerelease/'
     'GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml')
t = Table.read(p, format='votable')
print("colonnes  :", list(t.colnames))
print("nb lignes :", len(t))
print()
for c in t.colnames:
    try:
        v = np.asarray(t[c])
        print(f"  {c:<28} {str(t[c].dtype):<12} n_uniq={len(set(v.tolist())):<7}"
              f" min={np.nanmin(v) if v.dtype.kind in 'fiu' else '-'}"
              f"  max={np.nanmax(v) if v.dtype.kind in 'fiu' else '-'}")
    except Exception as e:
        print(f"  {c:<28} {t[c].dtype}  ({e})")

n_src = len(set(np.asarray(t['source_id']).tolist()))
print(f"\nnb sources uniques : {n_src}")
if n_src <= 20:
    for sid in sorted(set(np.asarray(t['source_id']).tolist())):
        m = np.asarray(t['source_id']) == sid
        print(f"   source {sid}: {m.sum()} transits")
print()
print("--- premieres lignes ---")
print(t[:6])
