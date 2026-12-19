"""Eclipse timing of the 1.186-d eclipsing binary per TESS sector vs the light-travel-time effect (LTTE)
predicted if the EB is the giant's 857-d companion. Fitting the LTTE amplitude gives M1/M2 dynamically."""
import glob, numpy as np
from astropy.io import fits
from scipy.optimize import brentq

def detrend(t, f, win=1.0):
    k = max(3, int(win / np.median(np.diff(t))))
    return f - np.array([np.median(f[max(0, i - k // 2):i + k // 2 + 1]) for i in range(len(f))])

def hlsp(fn):
    d = fits.open(fn)[1].data
    col = next(c for c in ('PDCSAP_FLUX', 'DET_FLUX', 'KSPSAP_FLUX') if c in d.columns.names)
    m = np.isfinite(d['TIME']) & np.isfinite(d[col]) & (d['QUALITY'] == 0)
    t, f = d['TIME'][m], d[col][m]
    return t, detrend(t, f / np.median(f) - 1)

def cutout(fn):
    d = fits.open(fn)[1].data
    t, F, q = d['TIME'], d['FLUX'], d['QUALITY']
    m = np.isfinite(t) & (q == 0) & np.all(np.isfinite(F), axis=(1, 2))
    t, F = t[m], F[m]
    yy, xx = np.mgrid[:11, :11]; r = np.hypot(yy - 5, xx - 5)
    f = F[:, r < 2.5].sum(1) - (r < 2.5).sum() * np.median(F[:, r >= 4.5], axis=1)
    return t, detrend(t, f / np.median(f) - 1)

sectors = {'S6': hlsp('tess/hlsp_qlp_tess_ffi_s0006-0000000436009284_tess_v01_llc.fits'),
           'S43': cutout(glob.glob('tess/x43/*.fits')[0]), 'S45': cutout(glob.glob('tess/x45/*.fits')[0]),
           'S71': hlsp(glob.glob('tess/hlsp_tess-spoc*s0071*.fits')[0]), 'S72': hlsp(glob.glob('tess/hlsp_tess-spoc*s0072*.fits')[0]),
           'S98': hlsp('tess/qlp98.fits'), 'S1751': hlsp(glob.glob('tess/hlsp_tess-spoc*s1751*.fits')[0])}
for k, (t, f) in sectors.items():
    m = np.abs(f) < 6 * 1.4826 * np.median(np.abs(f))
    sectors[k] = (t[m], f[m])

# --- Gaia outer orbit -> LTTE of the companion (per unit M1/M2)
P_out, e, w = 857.4602, 0.290324, np.radians(322.6313)
tp = 2455197.5 + 2739.375 - 307.6639 - 2457000   # BTJD of periastron (checked on Gaia epoch RVs)
a1sini_s = 20.3934 * 857.4602 * 86400 * np.sqrt(1 - e**2) / (2 * np.pi) / 299792.458  # seconds
def z1_over_c(t):  # giant's line-of-sight position / c, in days (positive = farther)
    M = 2 * np.pi * (t - tp) / P_out
    E = M.copy()
    for _ in range(60):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return a1sini_s * (1 - e**2) / (1 + e * np.cos(nu)) * np.sin(w + nu) / 86400

# --- template from all data at a trial ephemeris; iterate period + per-sector shifts
P = 1.18572
T0 = 3260.0
allt = np.concatenate([s[0] for s in sectors.values()]); allf = np.concatenate([s[1] for s in sectors.values()])
def template(t, f, P, T0, nb=300):
    ph = np.mod(t - T0, P) / P
    b = np.linspace(0, 1, nb + 1)
    prof = np.array([np.median(f[(ph >= b[i]) & (ph < b[i + 1])]) if np.any((ph >= b[i]) & (ph < b[i + 1])) else 0 for i in range(nb)])
    prof = np.convolve(np.r_[prof[-2:], prof, prof[:2]], np.ones(5) / 5, mode='same')[2:-2]
    c = (b[:-1] + b[1:]) / 2
    return lambda x: np.interp(np.mod(x, 1), np.r_[c - 1, c, c + 1], np.r_[prof, prof, prof])

# refine P with sector shifts (2 iterations)
for it in range(3):
    tmpl = template(allt, allf, P, T0)
    rows = []
    for k, (t, f) in sectors.items():
        dts = np.linspace(-0.12, 0.12, 2401)
        chi = np.array([np.sum((f - tmpl((t - T0 - dt) / P))**2) for dt in dts])
        i = np.argmin(chi)
        a, b_, c_ = np.polyfit(dts[max(0, i - 20):i + 21], chi[max(0, i - 20):i + 21], 2)
        dt = -b_ / (2 * a)
        resid = f - tmpl((t - T0 - dt) / P)
        s2 = np.sum(resid**2) / (len(f) - 1)
        err = np.sqrt(s2 / a) if a > 0 else 0.05   # delta chi2 = 1 with chi2 scaled by s2
        rows.append((k, np.median(t), dt, err, len(f))); print(it, k, round(dt*1440,2), round(err*1440,2), len(f)) if it == 0 else None
    tm = np.array([r[1] for r in rows]); dt = np.array([r[2] for r in rows]); er = np.array([r[3] for r in rows])
    # fit dt = c0 + c1*(t-T0) [period correction] + A * (-z1/c) [LTTE of companion = -(M1/M2) z1/c]
    X = np.vstack([np.ones_like(tm), tm - T0, -z1_over_c(tm)]).T
    W = 1 / er
    c, *_ = np.linalg.lstsq(X * W[:, None], dt * W, rcond=None)
    cov = np.linalg.inv((X * W[:, None]).T @ (X * W[:, None]))
    X0 = X[:, :2]
    c0, *_ = np.linalg.lstsq(X0 * W[:, None], dt * W, rcond=None)
    P = P * (1 + c[1]); T0 = T0 + c[0]
    if it < 2:
        continue
    chi_l = np.sum(((dt - X @ c) / er)**2); chi_0 = np.sum(((dt - X0 @ c0) / er)**2)
    print(f'P_EB = {P:.7f} d   (T0 = BTJD {T0:.4f})')
    print(f'{"sector":6s} {"BTJD":>8s} {"O-C (min)":>10s} {"err":>6s}  {"LTTE pred for M1/M2=0.83 (min)":>30s}')
    pred = -z1_over_c(tm) * 0.83
    lin = X0 @ c0
    for (k, tmed, d, ee, n), p in zip(rows, pred):
        print(f'{k:6s} {tmed:8.1f} {(d - (c[0] + c[1]*(tmed-T0)))*1440:+10.2f} {ee*1440:6.2f}  {p*1440:+30.2f}')
    print(f'LTTE amplitude factor A = M1/M2 = {c[2]:.3f} +- {np.sqrt(cov[2,2]):.3f}   chi2 with LTTE {chi_l:.1f} vs linear only {chi_0:.1f} (dof {len(tm)-3} / {len(tm)-2})')
    f_m = 0.6618
    for q in (c[2] - np.sqrt(cov[2, 2]), c[2], c[2] + np.sqrt(cov[2, 2])):
        if q > 0:
            M2 = f_m * (1 + q)**2
            print(f'   M1/M2={q:.3f} -> M2 = {M2:.2f}  M1 = {q*M2:.2f} Msun')
