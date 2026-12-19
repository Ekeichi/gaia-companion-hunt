"""Power density of TESS-SPOC S71+S72 PDCSAP; locate the oscillation hump (numax) of the giant; mass from numax + parallax radius."""
import glob, numpy as np
from astropy.io import fits
from astropy.timeseries import LombScargle

ts, fs = [], []
for fn in sorted(glob.glob('tess/hlsp_tess-spoc*s007[12]*.fits')) + sorted(glob.glob('tess/qlp98.fits')):
    d = fits.open(fn)[1].data
    col = 'PDCSAP_FLUX' if 'PDCSAP_FLUX' in d.columns.names else 'DET_FLUX'
    t, f, q = d['TIME'], d[col], d['QUALITY']
    m = np.isfinite(t) & np.isfinite(f) & (q == 0)
    t, f = t[m], f[m] / np.nanmedian(f[m]) - 1
    # remove slow trends (>~3 d) with a running median so the ~1 d oscillations survive
    k = int(3.0 / np.median(np.diff(t)))
    trend = np.array([np.median(f[max(0, i - k // 2):i + k // 2]) for i in range(0, len(f))]) if len(f) < 40000 else f * 0
    f = f - trend
    f = np.clip(f, -5 * f.std(), 5 * f.std())
    print(f'{fn.split("/")[-1][:60]}: {col} n={len(t)} span {t.min():.1f}-{t.max():.1f} rms={f.std()*1e6:.0f} ppm')
    ts.append(t); fs.append(f)

for label, sel in [('S71+S72', slice(0, 2)), ('S98', slice(2, 3))]:
    t = np.concatenate(ts[sel]); f = np.concatenate(fs[sel])
    nu = np.linspace(1, 60, 3000)   # microHz
    p = LombScargle(t * 86400, f).power(nu * 1e-6, normalization='psd')
    pd = p * 4 / len(t) * (t.max() - t.min()) * 86400 / 1e6 * 1e12 / 1e6  # rough ppm^2/uHz scaling (shape matters, not units)
    # smooth with a ~4 uHz box to see the hump
    w = int(4 / (nu[1] - nu[0]))
    sm = np.convolve(pd, np.ones(w) / w, mode='same')
    # divide by a power law background fitted in log space away from 5-25 uHz edge effects
    lg = np.polyfit(np.log(nu), np.log(sm), 2)
    ratio = sm / np.exp(np.polyval(lg, np.log(nu)))
    print(f'\n{label}: smoothed PSD / quadratic-log background (peaks = excess power)')
    for a in range(0, 3000, 100):
        print(f'  {nu[a]:5.1f} uHz  PSD={sm[a]:10.3g}  ratio={ratio[a]:5.2f}')
    i = np.argmax(ratio[(nu > 4) & (nu < 40)]) + np.searchsorted(nu, 4)
    print(f'  max excess at {nu[i]:.1f} uHz (ratio {ratio[i]:.2f})')

# expected numax for given mass, R from parallax, Teff 4500
for R in (22.4, 23.7):
    print(f'R={R}:', {M: round(3090 * M / R**2 / np.sqrt(4500 / 5772), 1) for M in (1.0, 1.5, 1.8, 2.2, 2.8, 5.3)}, 'uHz')
