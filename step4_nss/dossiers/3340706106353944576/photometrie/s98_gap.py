"""Robustness of the missing eclipses at the start of TESS S98 (claimed occultation of the inner binary by the giant).
For every predicted eclipse in BTJD 3990-4004: depth scale from (a) apertures r=1.5/2.5/3.5 px with two background
estimators, (b) the brightest single pixel, (c) QLP SAP/SYS_RM; plus the target centroid and PSF width per cadence,
and a reference star in the cutout. Then stacked difference images for 'missing' vs 'normal' eclipses.
usage: s98_gap.py -> s98_gap.csv, s98_gap.png"""
import json, sys, glob, numpy as np, pandas as pd
from astropy.io import fits
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from common import D, aperture
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = __file__.rsplit('/', 1)[0]
E = json.load(open(f'{HERE}/ephem.json'))
P, T0 = E['P'], E['T0']
r98 = [r for r in E['sectors'] if r['sector'] == 98][0]
oc = r98['Tmin'] - (T0 + r98['E'] * P)
k = E['template']


def shape(t, tc, prim):
    d, t14, t23 = (k['d1'], k['t14a'], k['t23a']) if prim else (k['d2'], k['t14b'], k['t23b'])
    x = np.abs(t - tc) / P; ing = max((t14 - t23) / 2, 1e-5)
    return d * np.clip((t14 / 2 - x) / ing, 0, 1)


h = fits.open(glob.glob(f'{D}/tess/x98/*.fits')[0]); d = h[1].data
t = d['TIME']; cube = d['FLUX'].astype(float); q = d['QUALITY']; ffi = d['FFI_FILE']
ok = np.isfinite(t) & np.all(np.isfinite(cube), axis=(1, 2)) & (t < 4006)
t, cube, q, ffi = t[ok], cube[ok], q[ok], ffi[ok]
print('cadences', len(t), 'unique FFI names', len(set(ffi)), 'dt min/max [min]', np.diff(t).min() * 1440, np.diff(t).max() * 1440)
med = np.median(cube[t > 3997], 0)
yy, xx = np.mgrid[:11, :11]
bk30 = med < np.percentile(med, 30)
corner = ((yy <= 1) | (yy >= 9)) & ((xx <= 1) | (xx >= 9)) & (med < np.percentile(med, 50))
lcs = {}
for r in [1.5, 2.5, 3.5]:
    ap, _, c = aperture(med, r)
    for bn, bm in [('faint30', bk30), ('corners', corner)]:
        lcs[f'r{r}_{bn}'] = cube[:, ap].sum(1) - ap.sum() * np.median(cube[:, bm], 1)
cy, cx = c
lcs['brightest_px'] = cube[:, cy, cx] - np.median(cube[:, bk30], 1)
# reference star: brightest pixel at >=3 px from the target
far = np.hypot(yy - cy, xx - cx) >= 3
ry, rx = np.unravel_index(np.argmax(np.where(far, med, 0)), med.shape)
rap = (np.abs(yy - ry) <= 1) & (np.abs(xx - rx) <= 1)
lcs['ref_star'] = cube[:, rap].sum(1) - rap.sum() * np.median(cube[:, bk30], 1)
print('target px', (cy, cx), 'ref star px', (ry, rx), 'ref/target flux', med[rap].sum() / med[np.hypot(yy-cy, xx-cx) <= 2.5].sum())
# centroid and width of target per cadence (5x5 box, background removed)
box = (np.abs(yy - cy) <= 2) & (np.abs(xx - cx) <= 2)
img = cube - np.median(cube[:, bk30], 1)[:, None, None]
wsum = img[:, box].sum(1)
xc = (img[:, box] * xx[box]).sum(1) / wsum; yc = (img[:, box] * yy[box]).sum(1) / wsum
wid = np.sqrt((img[:, box] * ((xx[box] - xc[:, None])**2 + (yy[box] - yc[:, None])**2)).sum(1) / wsum)
ql = fits.open(f'{D}/tess/qlp98.fits')[1].data
qt = ql['TIME']; qm = np.isfinite(qt) & (qt < 4006)
for col in ['SAP_FLUX', 'SYS_RM_FLUX']:
    lcs['QLP_' + col] = np.interp(t, qt[qm & np.isfinite(ql[col])], ql[col][qm & np.isfinite(ql[col])], left=np.nan, right=np.nan)

rows = []
for n in range(int(np.floor((3990 - T0 - oc) / (P / 2))), int(np.ceil((4004 - T0 - oc) / (P / 2)))):
    tc = T0 + oc + n * P / 2
    prim = n % 2 == 0
    m = np.abs(t - tc) < 0.3
    if m.sum() < 40 or np.sum(np.abs(t[m] - tc) < 0.05) < 5:
        continue
    row = dict(tc=tc, kind='prim' if prim else 'sec', qual_frac=float(np.mean(q[m] != 0)), xc=float(np.median(xc[m])), yc=float(np.median(yc[m])),
               width=float(np.median(wid[m])))
    s = shape(t[m], tc, prim)
    for name, y in lcs.items():
        mm = np.isfinite(y[m])
        if mm.sum() < 40:
            row[name] = np.nan; continue
        A = np.vstack([np.ones(mm.sum()), t[m][mm] - tc, (t[m][mm] - tc)**2, -s[mm]]).T   # quadratic baseline for scattered light
        cf, *_ = np.linalg.lstsq(A, y[m][mm], rcond=None)
        res = y[m][mm] - A @ cf
        e = np.sqrt(np.linalg.inv(A.T @ A)[3, 3] * np.var(res))
        row[name] = cf[3] / cf[0]; row['e_' + name] = e / cf[0]
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(f'{HERE}/s98_gap.csv', index=False, float_format='%.5g')
pd.set_option('display.width', 250)
print(df[['tc', 'kind', 'qual_frac', 'xc', 'yc', 'width', 'r2.5_faint30', 'e_r2.5_faint30', 'r1.5_corners', 'r3.5_corners', 'brightest_px', 'QLP_SAP_FLUX', 'QLP_SYS_RM_FLUX', 'ref_star', 'e_ref_star']].round(3).to_string())

# stacked difference images: missing (3991.5-3995.7) vs normal (3996.3-4004)
def stack(sel):
    D_ = []
    for tc in df.tc[sel]:
        i_in = np.abs(t - tc) < 0.045
        lo = (t > tc - 0.30) & (t < tc - 0.12); hi = (t > tc + 0.12) & (t < tc + 0.30)
        if i_in.sum() > 3 and lo.sum() > 3 and hi.sum() > 3:
            o = 0.5 * (img[lo].mean(0) + img[hi].mean(0))
            D_.append((o - img[i_in].mean(0)) / o[cy, cx])
    return np.mean(D_, 0), np.std(D_, 0) / np.sqrt(len(D_)), len(D_)

miss = (df.tc > 3991.5) & (df.tc < 3995.7); norm = (df.tc > 3996.3)
dm, em, nm = stack(miss); dn, en, nn = stack(norm)
pr = med / med[cy, cx]
for lab, dd, ee, nn_ in [('missing', dm, em, nm), ('normal', dn, en, nn)]:
    A = np.sum(dd[box] * pr[box] / ee[box]**2) / np.sum(pr[box]**2 / ee[box]**2)
    eA = 1 / np.sqrt(np.sum(pr[box]**2 / ee[box]**2))
    print(f'stacked diff image, {lab:7s} ({nn_} events): PSF-scaled amplitude = {A*1e6:.0f} ± {eA*1e6:.0f} ppm of peak pixel')
fig, ax = plt.subplots(2, 3, figsize=(17, 10))
ax[0, 0].plot(t, lcs['r2.5_faint30'] / np.nanmedian(lcs['r2.5_faint30'][t > 3997]), ',k'); ax[0, 0].set_ylim(0.95, 1.01); ax[0, 0].set_title('target r=2.5 (faint30 bkg)')
ax[0, 1].plot(t, lcs['ref_star'] / np.nanmedian(lcs['ref_star'][t > 3997]), ',b'); ax[0, 1].set_ylim(0.8, 1.2); ax[0, 1].set_title(f'reference star px {ry},{rx}')
ax[0, 2].plot(t, xc - np.median(xc), ',r', label='x'); ax[0, 2].plot(t, yc - np.median(yc), ',g', label='y'); ax[0, 2].plot(t, wid - np.median(wid), ',k', label='width')
ax[0, 2].set_ylim(-0.2, 0.2); ax[0, 2].legend(); ax[0, 2].set_title('target centroid / width [px]')
for a in ax[0]:
    a.set_xlim(3990, 4004)
    for tc, kd in zip(df.tc, df.kind):
        a.axvline(tc, color='r' if kd == 'prim' else 'c', lw=0.5)
for a, im, ti in [(ax[1, 0], dm * 1e3, f'diff image, {nm} "missing" eclipses [ppt of peak]'), (ax[1, 1], dn * 1e3, f'diff image, {nn} normal eclipses'),
                  (ax[1, 2], pr * 1e3 * 0.0045, 'expected (0.45% x oot image)')]:
    p = a.imshow(im, origin='lower', vmin=-1, vmax=5); plt.colorbar(p, ax=a); a.set_title(ti)
plt.tight_layout(); plt.savefig(f'{HERE}/s98_gap.png', dpi=75)
