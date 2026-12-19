"""Shared bits for the dynamics angle: Gaia DR4 outer orbit, light-time of the giant, TESS loaders.
Times are BTJD = BJD_TDB - 2457000 throughout. Data: data/hd245040 at the repo root (not versioned), or $C3340."""
import glob, os
import numpy as np
from astropy.io import fits

DATA = os.environ.get('C3340', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'data', 'hd245040'))
C_KMS, AU_KM, RSUN_KM, DAY = 299792.458, 1.495978707e8, 6.957e5, 86400.0

# Gaia DR4 nss_two_body_orbit, AstroSpectroSB1 (solution 4329405996008423489). t_periastron is days from J2017.5 (JD 2457936.875).
G = dict(P=857.4602437859792, sP=0.8831284, Tp=2457936.875 - 307.6638883573395 - 2457000, sTp=1.65066,
         e=0.290324220389626, se=0.0037150173, w=322.63133360944994, sw=0.88946, i=87.73006927048034, si=0.34886116,
         K1=20.393444262272197, sK1=0.23722482, gamma=32.80142606818134, a0=1.8002051646698227, sa0=0.010710806,
         plx=1.1636777931906648, splx=0.012846333, plx_bias=-0.06391456365986063)


def kepler_E(M, e):
    E = np.array(M, float) + e * np.sin(M)
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def true_anom(t, P, Tp, e):
    E = kepler_E(2 * np.pi * (np.asarray(t, float) - Tp) / P, e)
    return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))


def rv1(t, P=G['P'], Tp=G['Tp'], e=G['e'], w=G['w'], K1=G['K1'], gamma=G['gamma']):
    nu = true_anom(t, P, Tp, e); wr = np.radians(w)
    return gamma + K1 * (np.cos(nu + wr) + e * np.cos(wr))


def z1_days(t, P=G['P'], Tp=G['Tp'], e=G['e'], w=G['w'], K1=G['K1']):
    """Giant's line-of-sight position / c in days (positive = farther from us; d/dt = (rv1-gamma)/c)."""
    nu = true_anom(t, P, Tp, e); wr = np.radians(w)
    a1sini_d = K1 * P * DAY * np.sqrt(1 - e**2) / (2 * np.pi) / C_KMS / DAY
    return a1sini_d * (1 - e**2) / (1 + e * np.cos(nu)) * np.sin(wr + nu)


def ltte_eb(t, A, **orb):
    """Light-time delay (days) of the inner EB if it is the giant's companion: z2 = -(M1/M2) z1, A = M1/M2."""
    return -A * z1_days(t, **orb)


def _norm(t, f, q, ok_bits=0):
    m = np.isfinite(t) & np.isfinite(f) & ((q & ~ok_bits) == 0)
    return t[m], f[m] / np.nanmedian(f[m])


def load_hlsp(fn, col):
    d = fits.open(fn)[1].data
    return _norm(d['TIME'], d[col].astype(float), d['QUALITY'].astype(int))


def cutout_phot(fn, r_ap=2.5, r_bk=4.5, center=None, qual_ok=False):
    """Own aperture photometry on a TESSCut cube: circular aperture on the brightest pixel, median annulus background."""
    d = fits.open(fn)[1].data
    t, F, q = d['TIME'], d['FLUX'].astype(float), d['QUALITY'].astype(int)
    m = np.isfinite(t) & np.all(np.isfinite(F), axis=(1, 2)) & ((q == 0) | qual_ok)
    t, F = t[m], F[m]
    med = np.nanmedian(F[::10], axis=0)
    ny, nx = med.shape
    cy, cx = center if center is not None else np.unravel_index(np.argmax(med), med.shape)
    yy, xx = np.mgrid[:ny, :nx]; r = np.hypot(yy - cy, xx - cx)
    ap, bk = r <= r_ap, r >= r_bk
    bkg = np.median(F[:, bk], axis=1)
    f = F[:, ap].sum(1) - ap.sum() * bkg
    return t, f / np.median(f), bkg


def lightcurves():
    """Best-available light curve per sector: SPOC PDCSAP when it exists, else QLP detrended flux."""
    tess = f'{DATA}/tess'
    out = {'S6': load_hlsp(f'{tess}/hlsp_qlp_tess_ffi_s0006-0000000436009284_tess_v01_llc.fits', 'KSPSAP_FLUX'),
           'S71': load_hlsp(glob.glob(f'{tess}/hlsp_tess-spoc*s0071*.fits')[0], 'PDCSAP_FLUX'),
           'S72': load_hlsp(glob.glob(f'{tess}/hlsp_tess-spoc*s0072*.fits')[0], 'PDCSAP_FLUX'),
           'S98': load_hlsp(f'{tess}/qlp98.fits', 'DET_FLUX'),
           'S1751': load_hlsp(glob.glob(f'{tess}/hlsp_tess-spoc*s1751*.fits')[0], 'PDCSAP_FLUX')}
    return out


EXPTIME = {'S6': 1800 / DAY, 'S71': 200 / DAY, 'S72': 200 / DAY, 'S98': 200 / DAY, 'S1751': 200 / DAY}

if __name__ == '__main__':   # self-check: RV curve derivative equals c * dz1/dt
    t = np.linspace(0, 900, 9001)
    dz = np.gradient(z1_days(t), t) * C_KMS
    assert np.allclose(dz, rv1(t) - G['gamma'], atol=0.05), np.max(np.abs(dz - rv1(t) + G['gamma']))
    print('ok: d(z1)/dt matches rv1 - gamma; a1 sin i =', G['K1'] * G['P'] * DAY * np.sqrt(1 - G['e']**2) / (2 * np.pi) / AU_KM, 'au')
