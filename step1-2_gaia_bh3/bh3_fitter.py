#!/usr/bin/env python3
"""Own orbit fitter for Gaia BH3 -- no kepmodel.

Model (along-scan, mas):
    w = ra*sin(psi) + dec*cos(psi) + plx*f_plx
        + mura*t_yr*sin(psi) + mudec*t_yr*cos(psi)
        + (B*X + G*Y)*sin(psi) + (A*X + F*Y)*cos(psi)

(cf. notebook cell 15 / Gaia collaboration convention:
   Delta_alpha* = B X + G Y ,  Delta_delta = A X + F Y ,
   A = a(cos w cos Om - sin w sin Om cos i)
   B = a(cos w sin Om + sin w cos Om cos i)
   F = -a(sin w cos Om + cos w sin Om cos i)
   G = -a(sin w sin Om - cos w cos Om cos i) )

Given the nonlinear orbit (P, e, M0):
    X = cos E - e ,  Y = sqrt(1-e^2) sin E ,  M = M0 + 2pi t/P
the 5 astrometric params AND the 4 Thiele-Innes constants (A,B,F,G)
enter LINEARLY -> solved by weighted least squares.

RV (primary, km/s):
    v = gamma + K1*(cos(omega+nu) + e*cos(omega))
    K1 = (2 pi / P) * a1_AU * sin(i) / sqrt(1-e^2)   [AU/yr -> km/s]
"""
import numpy as np
import pandas as pd
from astropy.time import Time

# ----------------------------------------------------------------- constants
TREF = 2017.5
M1_SUN = 0.76                     # primary mass, solar masses (paper Table 3)
AUYR_TO_KMS = 4.740470446         # 1 AU/yr in km/s
DAY_PER_YR = 365.25
TWOPI = 2.0 * np.pi

# NOTE column order: X*sinpsi, X*cospsi, Y*sinpsi, Y*cospsi  ->  B, A, G, F
ASTRO_LIN = ['ra', 'dec', 'plx', 'mura', 'mudec', 'B', 'A', 'G', 'F']


# ----------------------------------------------------------------- kepler
def solve_kepler(M, e, itmax=30):
    """Solve E - e sin E = M (vectorised Newton, Danby starter, fixed iters)."""
    M = np.mod(M, TWOPI)
    E = M + 0.85 * e * np.where(M < np.pi, 1.0, -1.0) * np.sin(M) + e * np.cos(M) * 0.0
    # safer classic starter then a fixed number of Newton steps
    E = M + e * np.sin(M) + 0.5 * e * e * np.sin(2.0 * M)
    for _ in range(itmax):
        E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    return E


def orbit_xy(P, e, M0, t):
    """Orbital-plane coordinates X=cosE-e, Y=sqrt(1-e^2) sinE (units of a)."""
    M = M0 + TWOPI * t / P
    E = solve_kepler(M, e)
    X = np.cos(E) - e
    Y = np.sqrt(1.0 - e * e) * np.sin(E)
    return X, Y


def true_anomaly(P, e, M0, t):
    M = M0 + TWOPI * t / P
    E = solve_kepler(M, e)
    return 2.0 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2),
                            np.sqrt(1 - e) * np.cos(E / 2))


# ----------------------------------------------------------------- Thiele-Innes
def ti_to_elements(A, B, F, G):
    """Invert Thiele-Innes -> (a_mas, i, Omega, omega) in rad (i,Om,om)."""
    u = np.hypot(A + G, B - F)     # a (1 + cos i)
    v = np.hypot(A - G, B + F)     # a (1 - cos i)
    a = 0.5 * (u + v)
    cosi = (u - v) / (u + v)
    cosi = np.clip(cosi, -1.0, 1.0)
    inc = np.arccos(cosi)
    Om_p_w = np.arctan2(B - F, A + G)
    Om_m_w = np.arctan2(B + F, A - G)
    Omega = 0.5 * (Om_p_w + Om_m_w)
    omega = 0.5 * (Om_p_w - Om_m_w)
    return a, inc, Omega, omega


def elements_to_ti(a, inc, Omega, omega):
    ci, si = np.cos(inc), np.sin(inc)
    cO, sO = np.cos(Omega), np.sin(Omega)
    cw, sw = np.cos(omega), np.sin(omega)
    A = a * (cO * cw - sO * sw * ci)
    B = a * (sO * cw + cO * sw * ci)
    F = a * (-cO * sw - sO * cw * ci)
    G = a * (-sO * sw + cO * cw * ci)
    return A, B, F, G


# ----------------------------------------------------------------- masses
def elements_rv_branch(a1, inc, Omega, omega):
    """Return the node branch in which the textbook RV formula holds.

    (Omega, omega) -> (Omega + 180, omega + 180) leaves A,B,F,G invariant, so
    the astrometry alone cannot fix the branch; the radial velocities do.
    Adopting this branch makes
        v_r = gamma + K [cos(omega + nu) + e cos(omega)]
    the correct expression (isotropic counterpart: -K in the raw branch).
    """
    return a1, inc, Omega + np.pi, omega + np.pi


def m2_from_mass_function(f, m1):
    """Solve M2^3/(M1+M2)^2 = f for M2 (cubic, positive real root)."""
    roots = np.roots([1.0, -f, -2.0 * f * m1, -f * m1 ** 2])
    real = [r.real for r in roots if abs(r.imag) < 1e-9 and r.real > 0]
    return max(real) if real else float('nan')


def mass_function(a1_mas, plx_mas, P_days):
    """f = a1_AU^3 / P_yr^2  (solar masses)."""
    a1_au = a1_mas / plx_mas
    P_yr = P_days / DAY_PER_YR
    return a1_au ** 3 / P_yr ** 2


# ----------------------------------------------------------------- data
def load_astrometry(path='epochast.dat'):
    cols = ('transit_id ccd_id obs_time_tcb centroid_pos_al centroid_pos_error_al '
            'parallax_factor_al scan_pos_angle outlier_flag').split()
    df = pd.read_csv(path, names=cols, sep=r'\s+', comment='#')
    n_tot = len(df)
    df = df[df.outlier_flag != 1].copy().reset_index(drop=True)
    t = Time(df.obs_time_tcb.values, format='jd', scale='tcb')
    df['t_yr'] = t.jyear - TREF
    df['t_day'] = (t.jyear - TREF) * DAY_PER_YR
    df['sinpsi'] = np.sin(np.deg2rad(df.scan_pos_angle.values))
    df['cospsi'] = np.cos(np.deg2rad(df.scan_pos_angle.values))
    return df, n_tot


def load_rv(path='epochrv.dat'):
    cols = 'transit_id obs_time_tcb radial_velocity radial_velocity_err'.split()
    df = pd.read_csv(path, names=cols, sep=r'\s+', comment='#')
    t = Time(df.obs_time_tcb.values, format='jd', scale='tcb')
    df['t_day'] = (t.jyear - TREF) * DAY_PER_YR
    return df


# ----------------------------------------------------------------- WLS
def wls(design, y, sigma):
    """Weighted least squares -> params, covariance, chi2."""
    W = 1.0 / sigma ** 2
    DtW = design.T * W
    cov = np.linalg.inv(DtW @ design)
    par = cov @ (DtW @ y)
    resid = y - design @ par
    chi2 = float(np.sum(resid ** 2 * W))
    return par, cov, chi2, resid


def astro_design(df, X, Y):
    s, c = df.sinpsi.values, df.cospsi.values
    ty, pp = df.t_yr.values, df.parallax_factor_al.values
    return np.column_stack([s, c, pp, ty * s, ty * c,
                            X * s, X * c, Y * s, Y * c])


def astro_elements(par):
    """(a1_mas, i, Omega, omega) from the 9 linear params (radians)."""
    d = dict(zip(ASTRO_LIN, par))
    return ti_to_elements(d['A'], d['B'], d['F'], d['G'])


def fit_astro_linear(df, P, e, M0):
    X, Y = orbit_xy(P, e, M0, df.t_day.values)
    D = astro_design(df, X, Y)
    par, cov, chi2, res = wls(D, df.centroid_pos_al.values,
                              df.centroid_pos_error_al.values)
    return dict(zip(ASTRO_LIN, par)), cov, chi2, res, X, Y
