"""Flux step expected if the giant hides the inner binary (EB light ~1-2% in TESS band): PSF-fit photometry with a
fitted plane background per cadence, so the flux level does not depend on an aperture background estimator.
PSF = empirical median image of BTJD 3997-4002 (corner-plane removed). Compares 3993.4-3995.5 with 3996.2-3998.3.
usage: s98_step.py"""
import sys, glob, numpy as np
from astropy.io import fits
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from common import D
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = __file__.rsplit('/', 1)[0]
h = fits.open(glob.glob(f'{D}/tess/x98/*.fits')[0]); d = h[1].data
t = d['TIME']; cube = d['FLUX'].astype(float); q = d['QUALITY']
ok = np.isfinite(t) & np.all(np.isfinite(cube), axis=(1, 2)) & (t > 3992.0) & (t < 4004)
t, cube = t[ok], cube[ok]
yy, xx = np.mgrid[:11, :11]
ref = (t > 3997) & (t < 4002)
med = np.median(cube[ref], 0)
edge = (yy == 0) | (yy == 10) | (xx == 0) | (xx == 10)
B = np.vstack([np.ones(edge.sum()), xx[edge], yy[edge]]).T
cb, *_ = np.linalg.lstsq(B, med[edge], rcond=None)
psf = med - (cb[0] + cb[1] * xx + cb[2] * yy)
core = np.hypot(yy - 5, xx - 5) <= 4          # fit region
X = np.vstack([psf[core], np.ones(core.sum()), xx[core], yy[core]]).T
coef = np.array([np.linalg.lstsq(X, im[core], rcond=None)[0] for im in cube])
F = coef[:, 0]
print(f'PSF-fit amplitude: median {np.median(F):.4f}; plane bkg {np.median(coef[:,1]):.0f} e/s/px (range {coef[:,1].min():.0f}-{coef[:,1].max():.0f})')
# mask eclipses at both conjunction types (template not needed: +-0.08 d around predicted minima)
P, T0, oc = 1.1857133, 3236.02938, 7.94 / 1440
ph = ((t - T0 - oc) / (P / 2) + 0.5) % 1 - 0.5
oot = np.abs(ph) * P / 2 > 0.09
a = oot & (t > 3993.4) & (t < 3995.5); b = oot & (t > 3996.2) & (t < 3998.3)
for lab, m in [('3993.4-3995.5 (no eclipses)', a), ('3996.2-3998.3 (eclipses back)', b)]:
    print(f'  {lab}: median F = {np.median(F[m]):.5f}, slope = {np.polyfit(t[m], F[m], 1)[0]*1e3:+.2f} ppt/d, n={m.sum()}')
fa, fb = np.median(F[a]), np.median(F[b])
# linear extrapolation of each side to the gap centre 3995.85 (scattered light decays across the gap)
pa = np.polyfit(t[a], F[a], 1); pb = np.polyfit(t[b], F[b], 1)
print(f'  step (medians) = {(fb/fa-1)*100:+.2f} %;  step extrapolated to 3995.85 = {(np.polyval(pb,3995.85)/np.polyval(pa,3995.85)-1)*100:+.2f} %')
fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
ax[0].plot(t, F / np.median(F[b]), ',k'); ax[0].plot(t[oot], F[oot] / np.median(F[b]), ',r'); ax[0].set_ylim(0.97, 1.01); ax[0].set_ylabel('PSF-fit flux')
ax[1].plot(t, coef[:, 1], ',g'); ax[1].set_ylabel('fitted bkg (e/s/px)'); ax[1].set_yscale('log')
plt.tight_layout(); plt.savefig(f'{HERE}/s98_step.png', dpi=75)

# eclipse depth scale in the PSF-fit flux (template x s + quadratic local baseline), same as s98_gap.py
import json
E = json.load(open(f'{HERE}/ephem.json')); k = E['template']
for n in range(int((3992.3 - T0 - oc) / (P / 2)) + 1, int((3998.5 - T0 - oc) / (P / 2)) + 1):
    tc = T0 + oc + n * P / 2
    d_, t14, t23 = (k['d1'], k['t14a'], k['t23a']) if n % 2 == 0 else (k['d2'], k['t14b'], k['t23b'])
    m = np.abs(t - tc) < 0.3
    if m.sum() < 40 or np.sum(np.abs(t[m] - tc) < 0.05) < 5:
        continue
    s = d_ * np.clip((t14 / 2 - np.abs(t[m] - tc) / P) / max((t14 - t23) / 2, 1e-5), 0, 1)
    A = np.vstack([np.ones(m.sum()), t[m] - tc, (t[m] - tc)**2, -s]).T
    cf, *_ = np.linalg.lstsq(A, F[m], rcond=None); r = F[m] - A @ cf
    print(f'  PSF-fit eclipse {tc:.3f} {"prim" if n % 2 == 0 else "sec "}: scale = {cf[3]/cf[0]:+.3f} ± {np.sqrt(np.linalg.inv(A.T @ A)[3, 3] * np.var(r))/cf[0]:.3f}')
