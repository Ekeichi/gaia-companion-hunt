"""Simple aperture photometry on a TESSCut cutout; prints the light curve binned per 0.5 d around the predicted occultation.
usage: tess_lc.py <cutout.fits> [t_pred_btjd]"""
import sys, numpy as np
from astropy.io import fits

f = fits.open(sys.argv[1])
d = f[1].data
t, flux, q = d['TIME'], d['FLUX'], d['QUALITY']
ok = np.isfinite(t) & (q == 0) & np.all(np.isfinite(flux), axis=(1, 2))
t, flux = t[ok], flux[ok]
med = np.nanmedian(flux, axis=0)
cy, cx = np.unravel_index(np.nanargmax(med[3:8, 3:8]), (5, 5)); cy += 3; cx += 3
yy, xx = np.mgrid[:med.shape[0], :med.shape[1]]
ap = (yy - cy)**2 + (xx - cx)**2 <= 2.5**2           # bright star (Tmag~8.5): generous round aperture
bk = med < np.percentile(med, 30)                     # faintest 30% pixels as background
lc = np.nansum(flux[:, ap], axis=1) - ap.sum() * np.nanmedian(flux[:, bk], axis=1)
lc /= np.nanmedian(lc)
print(f'{sys.argv[1]}: {len(t)} good cadences, BTJD {t.min():.2f}-{t.max():.2f}, aperture {ap.sum()} px at ({cy},{cx})')
print(f'  rms (raw, all) = {np.std(lc)*100:.3f}%   min/max of 0.5-d bins below')
edges = np.arange(np.floor(t.min()), t.max() + 0.5, 0.5)
idx = np.digitize(t, edges)
tp = float(sys.argv[2]) if len(sys.argv) > 2 else None
for i in sorted(set(idx)):
    m = idx == i
    if m.sum() < 5:
        continue
    tag = '' if tp is None else f'  (t-t_pred={edges[i-1]+0.25-tp:+.1f} d)'
    print(f'  {edges[i-1]+0.25:9.2f}  {(np.median(lc[m])-1)*100:+7.3f}%  n={m.sum()}{tag}')
