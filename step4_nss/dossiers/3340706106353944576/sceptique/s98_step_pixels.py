"""Is the +1.1 % flux rise at BTJD 3995.0-3995.2 (background nominal) a point-source brightening at the target
(uniform fractional change over the PSF) or a PSF/pointing/focus systematic (core and wings change differently)?
Also checks 3993.2-3994.9 (eclipses missing) vs 3996.6-3998.5 (eclipses back) the same way."""
import sys, glob
import numpy as np
from astropy.io import fits
sys.path.insert(0, '../dynamique')
from common import DATA
fn = glob.glob(f'{DATA}/tess/x98/*.fits')[0]
d = fits.open(fn)[1].data
t, F, q = d['TIME'], d['FLUX'].astype(float), d['QUALITY']
m = np.isfinite(t) & np.all(np.isfinite(F), axis=(1, 2)) & ((q & (1 | 4 | 8 | 32 | 128)) == 0) & (np.nansum(F, axis=(1, 2)) != 0)
t, F, q = t[m], F[m], q[m]
yy, xx = np.mgrid[:F.shape[1], :F.shape[2]]
cy, cx = np.unravel_index(np.argmax(np.nanmedian(F[::20], 0)), F.shape[1:])
r = np.hypot(yy - cy, xx - cx)
B = np.median(F[:, r >= 4.5], axis=1)[:, None, None]
S = F - B                                     # background-subtracted cube
core, ring1, ring2 = r <= 1.0, (r > 1.0) & (r <= 2.0), (r > 2.0) & (r <= 3.2)

def stats(lo, hi):
    w = (t >= lo) & (t < hi)
    I = np.median(S[w], axis=0)
    cyx = [(I[r <= 2.5] * g[r <= 2.5]).sum() / I[r <= 2.5].sum() for g in (yy, xx)]
    return I, cyx, np.median(B[w])

def compare(a, b, tag):
    Ia, ca, ba = stats(*a); Ib, cb, bb = stats(*b)
    fr = lambda msk: Ib[msk].sum() / Ia[msk].sum() - 1
    print(f'{tag}: total(r<=3.2) {fr(r<=3.2)*100:+.2f}%  core {fr(core)*100:+.2f}%  ring1-2px {fr(ring1)*100:+.2f}%  '
          f'ring2-3.2px {fr(ring2)*100:+.2f}%  | centroid shift dy {cb[0]-ca[0]:+.3f} dx {cb[1]-ca[1]:+.3f} px | bkg {ba:.0f}->{bb:.0f} e/s/px')
    ratio = Ib / Ia - 1
    print('   per-pixel fractional change (%) on the 5x5 core:\n', np.round(100 * ratio[cy-2:cy+3, cx-2:cx+3], 2))

compare((3994.75, 3994.96), (3995.15, 3995.32), 'step 3995.0-3995.2')
compare((3993.2, 3994.9), (3996.6, 3998.5), 'missing-eclipse span vs after recovery')
compare((3997.0, 3998.5), (3999.0, 4000.5), 'control: two quiet spans after recovery')
print('quality flags set (any) in 3994.7-3995.4:', np.unique(q[(t > 3994.7) & (t < 3995.4)]))
