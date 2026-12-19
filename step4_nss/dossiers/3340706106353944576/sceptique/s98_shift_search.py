"""Skeptic check of the S98 'missing eclipses': are the eclipses really absent, or merely displaced in time (time-stamp
error, wrong ephemeris)? Slide a 3.2-h box (depth fit with local linear baseline) over BTJD 3992.2-3995.3 on own TESScut
photometry and compare with the same search after 3996.6, where eclipses are present. Also: mean flux level vs time."""
import sys, glob
import numpy as np
from astropy.io import fits
sys.path.insert(0, '../dynamique')
from common import DATA

BAD = 1 | 4 | 8 | 32 | 128
fn = glob.glob(f'{DATA}/tess/x98/*.fits')[0]
d = fits.open(fn)[1].data
t, F, q = d['TIME'], d['FLUX'].astype(float), d['QUALITY']
m = np.isfinite(t) & np.all(np.isfinite(F), axis=(1, 2)) & ((q & BAD) == 0) & (np.nansum(F, axis=(1, 2)) != 0)
t, F = t[m], F[m]
yy, xx = np.mgrid[:F.shape[1], :F.shape[2]]
cy, cx = np.unravel_index(np.argmax(np.nanmedian(F[::20], 0)), F.shape[1:])
r = np.hypot(yy - cy, xx - cx); ap, bk = r <= 2.5, r >= 4.5
bkg = np.median(F[:, bk], axis=1)
f = F[:, ap].sum(1) - ap.sum() * bkg; f /= np.median(f[(t > 3997) & (t < 4003)])
HW = 3.2 / 24 / 2

def box(tc):
    w = np.abs(t - tc) < 0.35
    if np.sum(np.abs(t[w] - tc) < HW) < 20 or np.sum(np.abs(t[w] - tc) >= HW) < 40:
        return np.nan, np.nan
    X = np.vstack([np.ones(w.sum()), t[w] - tc, (np.abs(t[w] - tc) < HW).astype(float)]).T
    c, res, *_ = np.linalg.lstsq(X, f[w], rcond=None)
    s2 = np.sum((f[w] - X @ c)**2) / (w.sum() - 3)
    return -c[2] / c[0] * 1e6, np.sqrt(np.linalg.inv(X.T @ X)[2, 2] * s2) * 1e6

for lo, hi, tag in [(3992.25, 3995.30, 'window with missing eclipses'), (3996.6, 3999.65, 'control after recovery')]:
    tcs = np.arange(lo, hi, 0.01)
    D = np.array([box(x) for x in tcs])
    good = np.isfinite(D[:, 0])
    k = np.argsort(-D[good, 0])[:6]
    print(f'{tag}: {good.sum()} trial centres; box depth median {np.nanmedian(D[:,0]):.0f} ppm, '
          f'robust sd {1.4826*np.nanmedian(np.abs(D[:,0]-np.nanmedian(D[:,0]))):.0f} ppm; deepest:',
          [(round(tcs[good][i], 2), int(D[good][i, 0])) for i in k])
# mean flux in 0.5-d bins (raw own aperture, normalised to 3997-4003) and background
for a in np.arange(3988.5, 4004, 0.5):
    w = (t >= a) & (t < a + 0.5)
    if w.sum() > 20:
        print(f'{a:7.1f}  flux {np.median(f[w]):.4f}  bkg/star {np.median(bkg[w]*ap.sum()/ (F[w][:,ap].sum(1)-ap.sum()*bkg[w])):.3f}  n {w.sum()}')
