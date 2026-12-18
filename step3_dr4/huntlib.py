"""Step 3 core library: injection + detection on REAL Gaia DR4 epoch astrometry.

Why this design
---------------
* **Real epochs.** The epoch template (time, scan angle, parallax factor,
  per-epoch AL uncertainty) comes from the *real* ESA Gaia DR4 prerelease epoch
  astrometry shipped in the epochalypse repo
  (`analysis/data/dr4_prerelease/`, 12 sources, G = 7.2 .. 20.5).  So the
  cadence, the scan-angle coverage, the baseline and the noise are real.
* **epochalypse injection.** The reflex signal is produced by
  `epochalypse.astrometry.simulate_along_scan`, i.e. jaxoplanet + the
  DR3-calibrated UEVA noise model -- the same code that made the catalog.
* **Controlled amplitude.** The companion mass is solved so that the star's
  angular semi-major axis equals a requested `alpha` [mas].  That makes the
  detectability metric of the paper directly controllable:
      SNR = sqrt(N) * (alpha/sigma_single) / (1 + (P/T)^2),  T = 5.5 yr.

Convention note
---------------
`simulate_along_scan` writes the reflex as `-(x cos psi + y sin psi)` while the
Gaia-LPC astrometric model writes the parallax/proper-motion terms as
`a sin psi + d cos psi`.  The two placements of sin/cos differ, BUT the reflex
term only ever contributes to the 4-dimensional subspace
span{X sin psi, Y sin psi, X cos psi, Y cos psi} either way, because the sky
projection of the orbit is a linear map of the orbital-plane coordinates (X, Y).
So a detection statistic built on that 4-column block fits the injected signal
*exactly* and delta-chi2 is convention-independent.  Only the *labels*
(i, Omega, omega) of a recovered orbit would be permuted, never the period or the
amplitude, which are what Step 3 measures.  This is verified in
`validate.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

EPOCHALYPSE_SRC = Path('/Users/antoine/gaia_hunt/epochalypse/src')
if str(EPOCHALYPSE_SRC) not in sys.path:
    sys.path.insert(0, str(EPOCHALYPSE_SRC))

from epochalypse.astrometry import simulate_along_scan  # noqa: E402
from epochalypse import constants as K  # noqa: E402

PRERELEASE = Path('/Users/antoine/gaia_hunt/epochalypse/analysis/data/'
                  'dr4_prerelease/GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml')
T_BASELINE_YR = K.DR4_BASELINE_YEARS          # 5.5
GAIA_EPOCH_JD = K.GAIA_EPOCH_TCB_JD
# TIMESYS timeorigin declared in the prerelease VOTable (JD, TCB); the
# obs_time_tcb values are nanoseconds elapsed since it.
GAIA_EPOCH_ORIGIN_JD = 2455197.5
DAYS_PER_YEAR = K.DAYS_PER_YEAR


# ---------------------------------------------------------------- templates
def _flat(col):
    """Flatten an astropy variable-length (arraysize='*') column to 1-D float."""
    parts = []
    for x in col:
        a = np.atleast_1d(np.asarray(x, dtype=float)) if not np.ma.isMaskedArray(x) \
            else np.atleast_1d(x.astype(float))
        parts.append(np.ma.filled(a, np.nan).astype(float))
    return np.concatenate(parts)


def load_templates(verbose=False):
    """The real ESA DR4 prerelease epoch tables, flattened to one row per CCD.

    The VOTable stores variable-length arrays (10 CCD measurements per
    transit), time in ns from the TIMESYS origin 2455197.5 (JD, TCB) and the
    scan angle in degrees.  We keep only measurements flagged
    `used_by_agis_al` and flatten to one row per measurement.

    Returns a list of dicts: source_id, t_yr (yr from the DR4 reference epoch),
    psi (rad), pfac, sigma (mas), gmag, n_epochs, n_transits.
    """
    from astropy.table import Table
    t = Table.read(str(PRERELEASE), format='votable')
    counts = np.array([len(np.atleast_1d(t['obs_time_tcb'][i]))
                       for i in range(len(t))])
    grp = np.repeat(np.arange(len(t)), counts)
    sid_row = np.asarray(t['source_id'])

    ns = np.concatenate([np.atleast_1d(np.ma.filled(
        np.asarray(t['obs_time_tcb'][i], dtype=float), np.nan))
        for i in range(len(t))])
    psi_deg = _flat(t['scan_pos_angle'])
    # parallax_factor_al is scalar *per transit* (the other columns are per CCD)
    pfac_row = np.asarray(t['parallax_factor_al'], dtype=float)
    pfac = np.repeat(pfac_row, counts)
    sig = _flat(t['centroid_pos_error_al'])
    used = _flat(t['used_by_agis_al'])
    gmag_row = np.asarray(t['g_mag'], dtype=float)

    jd = GAIA_EPOCH_ORIGIN_JD + ns / (86400.0 * 1e9)
    t_yr_all = (jd - GAIA_EPOCH_JD) / DAYS_PER_YEAR
    sid_all = sid_row[grp]
    gmag_all = gmag_row[grp]

    out = []
    for s in np.unique(sid_all):
        m = (sid_all == s) & (used > 0.5) & np.isfinite(t_yr_all) \
            & np.isfinite(psi_deg) & np.isfinite(pfac) & np.isfinite(sig) & (sig > 0)
        if m.sum() < 20:
            continue
        tv = t_yr_all[m]
        order = np.argsort(tv)
        n_transits = len(np.unique(grp[m]))
        d = dict(source_id=int(s), t_yr=tv[order],
                 psi=np.radians(psi_deg[m][order]), pfac=pfac[m][order],
                 sigma=sig[m][order], gmag=float(np.median(gmag_all[m])),
                 n_epochs=int(m.sum()), n_transits=int(n_transits))
        if verbose:
            print(f"  {d['source_id']:>22}  G={d['gmag']:5.2f}  "
                  f"n_ccd={d['n_epochs']:>4}  n_transit={n_transits:>4}  "
                  f"span={tv.max()-tv.min():5.2f} yr  "
                  f"sig_med={np.median(d['sigma']):.3f} mas")
        out.append(d)
    out.sort(key=lambda d: d['gmag'])
    return out


# ------------------------------------------------------- companion solver
def alpha_of_mass(period_yr, mp_msun, mstar=1.0, parallax_mas=1.0):
    """Star's angular semi-major axis [mas]: Mp/(Mstar+Mp) * a * parallax."""
    mtot = mstar + mp_msun
    a_au = (period_yr**2 * mtot)**(1.0 / 3.0)
    return mp_msun / mtot * a_au * parallax_mas


def solve_companion_mass(period_yr, alpha_mas, mstar=1.0, parallax_mas=1.0):
    """Companion mass [Msun] giving the star an angular semi-major axis alpha.

    Inverse of `alpha_of_mass` by bracketed root finding (monotonic in Mp).
    An earlier hand-rolled Newton used a wrong derivative and silently stopped
    ~30% short at large alpha -- do not hand-roll this.
    """
    from scipy.optimize import brentq

    def g(mp):
        return alpha_of_mass(period_yr, mp, mstar, parallax_mas) - alpha_mas

    return brentq(g, 0.0, 1e4, xtol=1e-16, rtol=1e-15, maxiter=300)


def a1_from_coeffs(p):
    """Thiele-Innes inversion: semi-major axis from the 4 orbital coefficients.

    `p` is (A, B, F, G) sitting on columns (X sin psi, Y sin psi, X cos psi,
    Y cos psi) i.e. Delta_alpha* = A X + B Y and Delta_delta = F X + G Y, so
        u = |(A+G, B-F)| = a1 (1 + cos i),  v = |(A-G, B+F)| = a1 (1 - cos i)
    Verified against the injected alpha to 1e-15 in validate.py.
    """
    u = np.hypot(p[0] + p[3], p[1] - p[2])
    v = np.hypot(p[0] - p[3], p[1] + p[2])
    return 0.5 * (u + v)


def snr_of(period_yr, alpha_mas, sigma_single, n_epochs):
    """The catalog's detectability metric (planets.py draw_one)."""
    return (np.sqrt(n_epochs) * (alpha_mas / sigma_single)
            / (1.0 + (period_yr / T_BASELINE_YR) ** 2))


def alpha_for_snr(period_yr, snr, sigma_single, n_epochs):
    return snr * sigma_single * (1.0 + (period_yr / T_BASELINE_YR) ** 2) / np.sqrt(n_epochs)


# ------------------------------------------------------------- injection
def inject(template, period_yr, ecc, alpha_mas, seed, *,
           mstar=1.0, parallax_mas=2.0, pmra=20.0, pmdec=-15.0,
           inc_deg=None, Omega_deg=None, omega_deg=None, M0_deg=None,
           rng=None):
    """Return (al_obs, al_reflex, truth) for one injected system.

    The 5-parameter astrometric part uses fiducial but realistic values; the
    interesting signal is the reflex.  `al_reflex` is the noiseless reflex in
    mas, so the caller can re-scale or re-use it cheaply.
    """
    rng = rng if rng is not None else np.random.default_rng(seed)
    inc = np.degrees(np.arccos(rng.uniform(-1, 1))) if inc_deg is None else inc_deg
    Om = rng.uniform(0, 360) if Omega_deg is None else Omega_deg
    w = rng.uniform(0, 360) if omega_deg is None else omega_deg
    M0 = rng.uniform(0, 360) if M0_deg is None else M0_deg

    mp_msun = solve_companion_mass(period_yr, alpha_mas, mstar, parallax_mas)
    comp = dict(mass_pl=mp_msun / K.MJUP_IN_MSUN, period=period_yr, ecc=ecc,
                inc=inc, Omega=Om, omega=w, M_anom=M0)
    kw = dict(mstar=mstar, rstar=1.0, parallax=parallax_mas,
              mu_alpha=pmra, mu_delta=pmdec, parallax_factor=template['pfac'],
              sigma_ueva=0.0, seed=int(seed) % (2**31))
    al0, _ = simulate_along_scan(template['t_yr'], template['psi'], [], **kw)
    al1, _ = simulate_along_scan(template['t_yr'], template['psi'], [comp], **kw)
    al0 = np.asarray(al0, dtype=float)
    reflex = np.asarray(al1, dtype=float) - al0
    truth = dict(period_yr=period_yr, ecc=ecc, alpha_mas=alpha_mas,
                 m_companion_msun=mp_msun, inc=inc, Omega=Om, omega=w, M0=M0,
                 snr=snr_of(period_yr, alpha_mas, np.median(template['sigma']),
                            len(template['t_yr'])))
    return al0 + reflex, reflex, truth


def add_noise(al_signal, template, seed):
    """Real per-epoch sigma, plus the epochalypse jitter (1 + 0.1 N(0,1))."""
    sigma = template['sigma']
    rng = np.random.default_rng(seed)
    jitter = 1.0 + 0.1 * rng.standard_normal(len(sigma))
    return al_signal + sigma * jitter * rng.standard_normal(len(sigma)), sigma * jitter


# --------------------------------------------------------- design matrices
def astro_columns(t, psi, pfac):
    s, c = np.sin(psi), np.cos(psi)
    return np.column_stack([s, c, pfac, t * s, t * c])


def orbit_xy(period_yr, ecc, M0_rad, t_yr):
    """Orbital-plane coordinates X = cosE - e, Y = sqrt(1-e^2) sinE."""
    M = np.mod(M0_rad + 2.0 * np.pi * t_yr / period_yr, 2.0 * np.pi)
    E = M + ecc * np.sin(M) + 0.5 * ecc * ecc * np.sin(2.0 * M)
    for _ in range(25):
        E = E - (E - ecc * np.sin(E) - M) / (1.0 - ecc * np.cos(E))
    return np.cos(E) - ecc, np.sqrt(1.0 - ecc * ecc) * np.sin(E)


def full_columns(t, psi, pfac, period_yr, ecc, M0_rad):
    X, Y = orbit_xy(period_yr, ecc, M0_rad, t)
    s, c = np.sin(psi), np.cos(psi)
    return np.column_stack([astro_columns(t, psi, pfac),
                            X * s, Y * s, X * c, Y * c])


def wls_chi2(D, y, w):
    """Weighted least squares chi2 for design D (n,k), data y, weights w=1/sig^2."""
    DtW = D.T * w
    A = DtW @ D
    b = DtW @ y
    try:
        p = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        p = np.linalg.lstsq(A, b, rcond=None)[0]
    r = y - D @ p
    return float(np.sum(r * r * w)), p


# ---------------------------------------------------- detection statistic
DEFAULT_PERIODS = np.exp(np.linspace(np.log(0.25), np.log(40.0), 190))
DEFAULT_ECCS = np.array([0.0, 0.15, 0.35, 0.55, 0.75, 0.9])
DEFAULT_M0 = np.arange(8) * 2.0 * np.pi / 8.0


def detect_statistic(t, psi, pfac, y, sigma, periods=None, eccs=None, m0s=None,
                     chunk=1500):
    """max delta-chi2 over a (P, e, M0) grid: 5-param null vs 9-param Keplerian.

    Returns (best_dchi2, {period, ecc, M0, alpha_amp}) of the best cell.
    The linear block is solved exactly by weighted least squares (Thiele-Innes
    style); only (P, e, M0) are searched, so this is exact, not approximate.
    """
    periods = DEFAULT_PERIODS if periods is None else periods
    eccs = DEFAULT_ECCS if eccs is None else eccs
    m0s = DEFAULT_M0 if m0s is None else m0s
    w = 1.0 / sigma**2
    D5 = astro_columns(t, psi, pfac)
    chi2_null, _ = wls_chi2(D5, y, w)
    DtW5 = D5.T * w
    yw = y * w

    best = np.inf
    best_cell = None
    # loop in chunks over (e, M0) -> vectorised over periods
    for ecc in eccs:
        for M0 in m0s:
            for lo in range(0, len(periods), chunk):
                pl = periods[lo:lo + chunk]
                B = len(pl)
                n = len(t)
                # design: (B, n, 9) built without a Python loop over periods
                s, c = np.sin(psi), np.cos(psi)
                D = np.empty((B, n, 9))
                D[:, :, 0:5] = D5[None, :, :]
                M = np.mod(M0 + 2.0 * np.pi * t[None, :] / pl[:, None], 2.0 * np.pi)
                E = M + ecc * np.sin(M) + 0.5 * ecc * ecc * np.sin(2.0 * M)
                for _ in range(25):
                    E = E - (E - ecc * np.sin(E) - M) / (1.0 - ecc * np.cos(E))
                X = np.cos(E) - ecc
                Y = np.sqrt(1.0 - ecc * ecc) * np.sin(E)
                D[:, :, 5] = X * s[None, :]
                D[:, :, 6] = Y * s[None, :]
                D[:, :, 7] = X * c[None, :]
                D[:, :, 8] = Y * c[None, :]
                Dw = D * w[None, :, None]
                A = np.einsum('bnk,bnl->bkl', Dw, D)
                b = np.einsum('bnk,n->bk', Dw, y)
                try:
                    p = np.linalg.solve(A, b[..., None])[..., 0]
                except np.linalg.LinAlgError:
                    p = np.stack([np.linalg.lstsq(A[i], b[i], rcond=None)[0]
                                  for i in range(B)])
                r = y[None, :] - np.einsum('bnk,bk->bn', D, p)
                chi2 = np.einsum('bn,bn,n->b', r, r, w)
                j = int(np.argmin(chi2))
                if chi2[j] < best:
                    best = float(chi2[j])
                    best_cell = dict(period=float(pl[j]), ecc=float(ecc),
                                     M0=float(M0),
                                     alpha_amp=float(a1_from_coeffs(p[j, 5:9])))
    return chi2_null - best, best_cell, chi2_null
