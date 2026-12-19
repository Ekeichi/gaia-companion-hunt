"""TESS light curve of the 1.186-d EB, prepared for shape modelling: SPOC PDCSAP (S71, S72, S1751) + QLP SAP (S98),
trend = running mean over exactly 3 P_EB (leaves any P_EB-periodic signal, incl. ellipsoidal, untouched), times corrected
for the LTTE in the 857-d orbit (A = M1/M2 = 0.88), S98 occultation window masked. Returns phase-binned curve."""
import glob, os
import numpy as np
from astropy.io import fits

TESS = os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'data', 'hd245040'), 'tess')
P, T0, A_LTTE = 1.1857112, 3259.9956, 0.88
P_out, e, w = 857.4602, 0.290324, np.radians(322.6313)
tp = 2455197.5 + 2739.375 - 307.6639 - 2457000                      # BTJD of periastron (DR4 orbit, J2017.5 reference)
a1sini_d = 20.3934 * P_out * 86400 * np.sqrt(1 - e**2) / (2 * np.pi) / 299792.458 / 86400


def z1c(t):
    """Giant's line-of-sight position / c in days (positive = farther); the EB's LTTE is -A*z1c."""
    M = 2 * np.pi * (t - tp) / P_out
    E = M.copy()
    for _ in range(60):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return a1sini_d * (1 - e**2) / (1 + e * np.cos(nu)) * np.sin(w + nu)


def detrend(t, f, win=3 * P):
    out = np.empty_like(f)
    segs = np.split(np.arange(len(t)), np.where(np.diff(t) > 0.5)[0] + 1)
    for s in segs:
        ts, fs = t[s], f[s]
        for j, tj in enumerate(ts):
            lo = min(max(tj - win / 2, ts[0]), max(ts[-1] - win, ts[0]))   # keep a full 3P window inside the segment
            m = (ts >= lo) & (ts <= lo + win)
            out[s[j]] = fs[j] / fs[m].mean() - 1
    return out


def load(which=('S71', 'S72', 'S98', 'S1751'), qlp=False):
    files = {'S71': glob.glob(f'{TESS}/hlsp_{"qlp" if qlp else "tess-spoc"}*s*0071*.fits')[0],
             'S72': glob.glob(f'{TESS}/hlsp_{"qlp" if qlp else "tess-spoc"}*s*0072*.fits')[0],
             'S98': f'{TESS}/qlp98.fits', 'S1751': glob.glob(f'{TESS}/hlsp_tess-spoc*s1751*.fits')[0],
             'S6': glob.glob(f'{TESS}/hlsp_qlp*s0006*.fits')[0]}
    out = {}
    for k in which:
        d = fits.open(files[k])[1].data
        col = 'PDCSAP_FLUX' if 'PDCSAP_FLUX' in d.columns.names else 'SAP_FLUX'
        t, f, q = d['TIME'], d[col], d['QUALITY']
        m = np.isfinite(t) & np.isfinite(f) & (q == 0)
        if k == 'S98':
            m &= t > 3997.0                                            # occultation / scattered-light window excluded
        t, f = t[m], f[m]
        r = detrend(t, f)
        g = np.abs(r - np.median(r)) < 6 * 1.4826 * np.median(np.abs(r - np.median(r)))
        out[k] = (t[g], r[g])
    return out


def fold(secs, nb=240):
    t = np.concatenate([s[0] for s in secs.values()]); f = np.concatenate([s[1] for s in secs.values()])
    tc = t + A_LTTE * z1c(t)                                            # remove the EB's light-time delay (-A z1c)
    ph = np.mod(tc - T0, P) / P
    edges = np.linspace(0, 1, nb + 1)
    i = np.digitize(ph, edges) - 1
    fb = np.array([np.mean(f[i == k]) for k in range(nb)])
    eb = np.array([np.std(f[i == k]) / np.sqrt((i == k).sum()) for k in range(nb)])
    return (edges[:-1] + edges[1:]) / 2, fb, eb, (tc, f)
