"""The 19.5 uHz (0.59 d) signal: period, shape, amplitude in TESS; where it sits on the pixels; is it in Gaia G epochs?"""
import glob, numpy as np, pyarrow.parquet as pq
from astropy.io import fits
from astropy.timeseries import LombScargle

def lc(fn):
    d = fits.open(fn)[1].data
    col = next(c for c in ('PDCSAP_FLUX', 'DET_FLUX', 'KSPSAP_FLUX', 'SAP_FLUX') if c in d.columns.names)
    t, f, q = d['TIME'], d[col], d['QUALITY']
    m = np.isfinite(t) & np.isfinite(f) & (q == 0)
    t, f = t[m], f[m] / np.nanmedian(f[m]) - 1
    k = int(2.0 / np.median(np.diff(t)))
    f = f - np.array([np.median(f[max(0, i - k // 2):i + k // 2 + 1]) for i in range(len(f))])
    return t, f

T, F = [], []
for fn in sorted(glob.glob('tess/hlsp_tess-spoc*s007[12]*.fits')) + ['tess/qlp98.fits', 'tess/hlsp_qlp_tess_ffi_s0006-0000000436009284_tess_v01_llc.fits']:
    t, f = lc(fn); T.append(t); F.append(f)
t, f = np.concatenate(T), np.concatenate(F)
fr = np.linspace(1 / 0.62, 1 / 0.57, 200000)
pw = LombScargle(t, f).power(fr)
f0 = fr[np.argmax(pw)]
fr2 = np.linspace(0.5 / 0.62, 0.5 / 0.57, 200000)
pw2 = LombScargle(t, f, nterms=2).power(fr2)
print(f'LS best period (1 harmonic) = {1/f0:.6f} d ; 2-term best = {1/fr2[np.argmax(pw2)]:.6f} d')
P = 1 / f0
for Ptry, lab in [(P, 'P'), (2 * P, '2P')]:
    ph = np.mod(t, Ptry) / Ptry
    bins = np.linspace(0, 1, 21)
    prof = [np.median(f[(ph >= a) & (ph < b)]) * 1e6 for a, b in zip(bins[:-1], bins[1:])]
    print(f'fold at {lab}={Ptry:.5f} d, ppm per 0.05 phase:', np.round(prof).astype(int))
for (tt, ff), name in zip(zip(T, F), ['S71', 'S72', 'S98', 'S6']):
    ph = np.mod(tt, P) / P
    prof = [np.median(ff[(ph >= a) & (ph < a + 0.05)]) for a in np.arange(0, 1, 0.05)]
    print(f'  {name}: peak-to-peak of folded profile = {(max(prof) - min(prof)) * 1e6:.0f} ppm')

# --- pixel localisation in S98 and S72 cutouts: amplitude of the P signal per pixel, in e/s
for cut in ['tess/x98/*.fits', 'tess/x72/*.fits']:
    d = fits.open(glob.glob(cut)[0])[1].data
    tt, FF, q = d['TIME'], d['FLUX'], d['QUALITY']
    m = np.isfinite(tt) & (q == 0) & np.all(np.isfinite(FF), axis=(1, 2))
    tt, FF = tt[m], FF[m]
    X = np.vstack([np.ones_like(tt), tt - tt.mean(), (tt - tt.mean())**2,
                   np.sin(2 * np.pi * tt / P), np.cos(2 * np.pi * tt / P),
                   np.sin(4 * np.pi * tt / P), np.cos(4 * np.pi * tt / P)]).T
    A = np.zeros((11, 11)); S = np.zeros((11, 11))
    for i in range(11):
        for j in range(11):
            y = FF[:, i, j]
            k = int(2.0 / np.median(np.diff(tt)))
            y = y - np.array([np.median(y[max(0, a - k // 2):a + k // 2 + 1]) for a in range(len(y))]) if False else y
            c, *_ = np.linalg.lstsq(X, y, rcond=None)
            A[i, j] = np.hypot(c[3], c[4]); S[i, j] = np.median(y)
    print(f'\n{cut}: amplitude of P-signal per pixel (e/s), rows=y, cols=x; and median flux')
    print(np.round(A).astype(int))
    print(np.round(S / 1000).astype(int), '(ke/s)')
    yy, xx = np.mgrid[:11, :11]
    print(f'  flux-weighted centre (x,y)=({(S*xx).sum()/S.sum():.2f},{(S*yy).sum()/S.sum():.2f}); amplitude-weighted centre=({(A*xx).sum()/A.sum():.2f},{(A*yy).sum()/A.sum():.2f})')
    print(f'  ratio amp/flux on brightest 9 px: {np.round((A/S)[4:7,4:7]*1e6).astype(int)} ppm')

# --- Gaia G epochs folded at P and 2P
ph_ = pq.read_table('ep_phot.parquet').to_pandas()
tg = ph_.g_obs_time.values + 2455197.5 - 2457000.0  # BTJD (BJD-2457000), Gaia time = BJD-2455197.5
g = ph_.g_flux.values / np.median(ph_.g_flux.values) - 1
sg = ph_.g_flux_error.values / np.median(ph_.g_flux.values)
print(f'\nGaia G: n={len(g)}, median err {np.median(sg)*1e6:.0f} ppm, rms {g.std()*1e6:.0f} ppm, robust rms {1.4826*np.median(np.abs(g-np.median(g)))*1e6:.0f} ppm')
for Ptry in (P, 2 * P):
    Xg = np.vstack([np.ones_like(tg), np.sin(2 * np.pi * tg / Ptry), np.cos(2 * np.pi * tg / Ptry),
                    np.sin(4 * np.pi * tg / Ptry), np.cos(4 * np.pi * tg / Ptry)]).T
    good = np.abs(g - np.median(g)) < 5 * 1.4826 * np.median(np.abs(g - np.median(g)))
    w = 1 / np.maximum(sg[good], 3e-4)
    c, *_ = np.linalg.lstsq(Xg[good] * w[:, None], g[good] * w, rcond=None)
    res = g[good] - Xg[good] @ c
    print(f'  fold at {Ptry:.5f} d: amp1={np.hypot(c[1],c[2])*1e6:.0f} ppm amp2={np.hypot(c[3],c[4])*1e6:.0f} ppm; rms {g[good].std()*1e6:.0f} -> {res.std()*1e6:.0f} ppm (n={good.sum()})')
    # same fit on TESS for comparison
    Xt = np.vstack([np.ones_like(t), np.sin(2 * np.pi * t / Ptry), np.cos(2 * np.pi * t / Ptry),
                    np.sin(4 * np.pi * t / Ptry), np.cos(4 * np.pi * t / Ptry)]).T
    ct, *_ = np.linalg.lstsq(Xt, f, rcond=None)
    print(f'  TESS same model: amp1={np.hypot(ct[1],ct[2])*1e6:.0f} ppm amp2={np.hypot(ct[3],ct[4])*1e6:.0f} ppm  phase1 TESS {np.degrees(np.arctan2(ct[2],ct[1])):.0f} vs Gaia {np.degrees(np.arctan2(c[2],c[1])):.0f} deg')
# Gaia LS periodogram around P
fg = np.linspace(0.05, 4, 200000)
pg = LombScargle(tg, g, sg).power(fg)
o = np.argsort(pg)[::-1]
top = []
for i in o:
    if all(abs(fg[i] - x) > 0.002 for x in top):
        top.append(fg[i])
    if len(top) == 6:
        break
print('  Gaia LS top periods (d):', [round(1 / x, 5) for x in top], ' power:', [round(pg[np.argmin(abs(fg - x))], 3) for x in top])
