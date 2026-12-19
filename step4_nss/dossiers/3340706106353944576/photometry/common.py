"""Shared loaders for the independent photometry checks of Gaia DR4 3340706106353944576 (TIC 436009284).
Data: data/hd245040 at the repo root (not versioned), or $C3340."""
import os, glob, numpy as np
from astropy.io import fits

D = os.environ.get('C3340', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'data', 'hd245040'))
RA, DEC = 83.63454888549, 11.6927016690136   # TIC position (Gaia DR2 epoch 2015.5)


def cutout(sector):
    """(t, cube, qual, wcs-header) of the TESScut cube for one sector, good cadences only."""
    f = glob.glob(f'{D}/tess/x{sector}/*.fits')[0]
    h = fits.open(f)
    d = h[1].data
    t, cube, q = d['TIME'], d['FLUX'].astype(float), d['QUALITY']
    ok = np.isfinite(t) & np.all(np.isfinite(cube), axis=(1, 2)) & (q & 0b0101001010111111 == 0)
    return t[ok], cube[ok], h[2].header


def aperture(med, r=2.5):
    """Round aperture on the brightest pixel of the central 5x5, plus faint-pixel background mask."""
    n = med.shape[0] // 2
    cy, cx = np.unravel_index(np.nanargmax(med[n-2:n+3, n-2:n+3]), (5, 5))
    cy, cx = cy + n - 2, cx + n - 2
    yy, xx = np.mgrid[:med.shape[0], :med.shape[1]]
    return (yy - cy)**2 + (xx - cx)**2 <= r**2, med < np.percentile(med, 30), (cy, cx)


def cut_lc(sector, r=2.5):
    t, cube, _ = cutout(sector)
    med = np.median(cube, axis=0)
    ap, bk, c = aperture(med, r)
    lc = cube[:, ap].sum(1) - ap.sum() * np.median(cube[:, bk], axis=1)
    return t, lc / np.median(lc)


def hlsp(sector):
    """Pipeline light curve: SPOC PDCSAP if present, else QLP DET/KSPSAP; quality==0 only."""
    sp = glob.glob(f'{D}/tess/hlsp_tess-spoc*s{sector:04d}*.fits')
    ql = glob.glob(f'{D}/tess/hlsp_qlp*s{sector:04d}*.fits') + ([f'{D}/tess/qlp98.fits'] if sector == 98 else [])
    f, col = (sp[0], 'PDCSAP_FLUX') if sp else (ql[0], None)
    d = fits.open(f)[1].data
    col = col or ('DET_FLUX' if 'DET_FLUX' in d.columns.names else 'KSPSAP_FLUX')
    t, y, q = d['TIME'], d[col].astype(float), d['QUALITY']
    ok = np.isfinite(t) & np.isfinite(y) & (q == 0)
    return t[ok], y[ok] / np.nanmedian(y[ok]), os.path.basename(f) + ':' + col


def flatten(t, y, win=0.5, mask=None, it=3):
    """Running median detrend (window win days), iteratively ignoring >3 sigma low outliers and masked points."""
    o = np.argsort(t); t, y = t[o], y[o]   # callers pass time-sorted data; kept for safety
    use = np.ones_like(y, bool) if mask is None else ~mask[o]
    lo, hi = np.searchsorted(t, t - win / 2), np.searchsorted(t, t + win / 2)
    for _ in range(it):
        tr = np.array([np.median(y[a:b][use[a:b]]) if use[a:b].any() else np.nan for a, b in zip(lo, hi)])
        r = y / tr - 1
        s = 1.4826 * np.nanmedian(np.abs(r[use] - np.nanmedian(r[use])))
        use &= ~(r < -3 * s)
    inv = np.argsort(o)
    return (y / tr)[inv], tr[inv]


def fold(t, t0, p):
    return ((t - t0) / p + 0.5) % 1 - 0.5
