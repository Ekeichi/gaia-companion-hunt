"""Are the 1.186-d eclipses present at the start of S98 (predicted outer occultation of the EB by the giant, BTJD 3988.7 +- 4)?"""
import numpy as np
exec(open('ltte.py').read().split('# refine P with sector shifts')[0])
P, T0, A = 1.1857112, 3259.9956, 0.88
tmpl = template(allt, allf, P, T0)
from astropy.io import fits
d = fits.open('tess/qlp98.fits')[1].data
for col in ('SAP_FLUX', 'DET_FLUX'):
    t, f, q = d['TIME'], d[col], d['QUALITY']
    m = np.isfinite(t) & np.isfinite(f) & ((q == 0) | ((q & 2048) > 0))
    t, f = t[m], f[m] / np.nanmedian(f[m]) - 1
    f = detrend(t, f, 1.0)
    tc = t - A * (-z1_over_c(t))            # remove LTTE
    model = tmpl((tc - T0) / P)
    print(col, ': eclipse-depth scale (1 = nominal) per window, from template regression')
    for a in np.arange(3988.5, 4004, 1.2):
        w = (t >= a) & (t < a + 2.4)
        if w.sum() < 200: continue
        X = np.vstack([np.ones(w.sum()), model[w]]).T
        c, res, *_ = np.linalg.lstsq(X, f[w], rcond=None)
        s = np.std(f[w] - X @ c)
        err = s / np.sqrt(np.sum((model[w] - model[w].mean())**2))
        ineclipse = np.sum(model[w] < -1500e-6)
        print(f'   BTJD {a:7.1f}-{a+2.4:7.1f}: scale = {c[1]:5.2f} +- {err:4.2f}   (n={w.sum()}, in-eclipse pts {ineclipse}, rms {s*1e6:.0f} ppm, flagged frac {np.mean((q[m][w] & 2048) > 0):.2f})')
