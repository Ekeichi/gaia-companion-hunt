#!/usr/bin/env python3
"""CORRECT DR4 epoch-astrometry pipeline.

The bug this fixes
------------------
`centroid_pos_al` in the DR4 epoch files is the *raw* along-scan centroid, not
a residual.  My first pipeline fitted its own 5-parameter single-star model and
took what was left.  That is wrong in two ways:

  1. The DR4-like single-star model has SIX parameters (the astrometric five
     plus a pseudocolour term); a 5-parameter fit leaves a ~90 mas residual
     where the correct one leaves ~1 mas.

  2. Even with a perfect single-star fit, the residuals are
     r = (I - H) d, so the orbit model must be projected by the SAME operator
     before comparison:
         H = X (X^T W X + Lambda)^-1 X^T W,   K = (X^T W X + Lambda)^-1 X^T W
         apply(v) = v - X @ (K @ v)
     Comparing the bare orbit with r is wrong whenever the orbit overlaps a
     single-star term -- above all when the period is comparable to or longer
     than the baseline.  (This is the point Claude made about BH3, made
     precise: it is not just "the period is unconstrained", it is that the
     single-star fit has *absorbed part of the orbit*.)

Both facts come from the reference implementation in ExoPlanetLab
(Hobbs 2026, arXiv:2611.13770, GPL-3.0): gaia_dr4_epoch.compute_al_residuals
and orbit.SingleStarProjector.

What this module provides
-------------------------
  residuals(sid)      -> dict with t (yr), psi (rad or deg), r (mas), sigma
                         (mas), X (N,6), K (6,N) on the matched epochs
  orbit_cols(P, e, M0, t)  -> the 4 AL model columns
  project(E, X, K)         -> (I - H) E, column-wise
  search(...)              -> the same frequency-uniform grid search as
                              search2, but with the projection applied and
                              only the 4 orbital amplitudes fitted
"""
import os
import sys

import numpy as np

sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
sys.path.insert(0, '/tmp/ExoPlanetLab')

EPL_CACHE = '/Users/antoine/gaia_hunt/dr4_epochs'
PRERELEASE = ('/Users/antoine/gaia_hunt/epochalypse/analysis/data/'
              'dr4_prerelease/GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml')

BASELINE_YR = 5.5
GOLD = (np.sqrt(5.0) - 1.0) / 2.0


# ── data ────────────────────────────────────────────────────────────────────

def residuals(sid, prerelease=False, model='6p_constrained_colour'):
    """DR4-like single-star residuals + the projector for source `sid`."""
    import gaia_dr4_epoch as G
    if prerelease:
        df = G.read_epoch_votable(PRERELEASE)
    else:
        df = G.read_epoch_votable(f'{EPL_CACHE}/EPOCH_{int(sid)}.xml')
    R = G.compute_al_residuals(df, int(sid), model=model)
    t = np.asarray(R['t_obs_day'], dtype=float) / 365.25     # days -> yr
    psi = np.asarray(R['scan_angle_rad'], dtype=float)
    r = np.asarray(R['along_scan_mas'], dtype=float)
    sig = np.asarray(R['sigma_mas'], dtype=float)
    X = np.asarray(R['proj_design'], dtype=float)
    K = np.asarray(R['proj_gain'], dtype=float)
    return dict(t=t, psi=psi, r=r, sig=sig, X=X, K=K,
                excess=float(R.get('excess_noise_mas') or np.nan),
                rms=float(np.std(r)), n=len(r))


def project(E, X, K):
    """(I - H) applied to the columns of E: E may be (N,) or (N, k)."""
    E = np.asarray(E, dtype=float)
    if E.ndim == 1:
        return E - X @ (K @ E)
    return E - X @ (K @ E)


# ── model ───────────────────────────────────────────────────────────────────

def kepler_xy(P_yr, e, M0, t):
    """(X, Y) of the Thiele-Innes decomposition at times t (yr)."""
    n = 2.0 * np.pi / P_yr
    M = np.mod(n * (t - t[0]) + M0, 2.0 * np.pi)
    E = M.copy()
    if e > 1e-9:
        for _ in range(60):
            d = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
            E = E - d
            if np.max(np.abs(d)) < 1e-13:
                break
    return np.cos(E) - e, np.sqrt(1.0 - e * e) * np.sin(E)


def orbit_cols(P_yr, e, M0, t, psi):
    """The 4 along-scan model columns for coefficients [A, F, B, G].

    dra = A X + F Y ;  ddec = B X + G Y ;
    AL  = dra sin(psi) + ddec cos(psi)
        = X sin(psi) A + Y sin(psi) F + X cos(psi) B + Y cos(psi) G
    """
    X, Y = kepler_xy(P_yr, e, M0, t)
    return np.column_stack([X * np.sin(psi), Y * np.sin(psi),
                            X * np.cos(psi), Y * np.cos(psi)])


def period_grid(P_min=0.10, P_max=40.0, n_per_peak=5.0,
                baseline=BASELINE_YR):
    dnu = 1.0 / (baseline * n_per_peak)
    nu = np.arange(1.0 / P_max, 1.0 / P_min + dnu, dnu)
    return 1.0 / nu


def a0_from_AG(A, F, B, G):
    """Semi-major axis (mas) from the Thiele-Innes coefficients."""
    u = np.hypot(A + G, B - F) / 2.0
    v = np.hypot(A - G, B + F) / 2.0
    return float(u + v)


def _wls(E, y, w):
    """Weighted least squares; E (N,k). Returns (chi2, coeffs)."""
    A = E * w[:, None]
    M = E.T @ A
    try:
        M = M + np.eye(E.shape[1]) * 1e-12 * np.trace(M) / E.shape[1]
        p = np.linalg.solve(M, A.T @ y)
    except np.linalg.LinAlgError:
        return np.inf, None
    res = y - E @ p
    return float(np.sum(w * res * res)), p


def _golden(f, lo, hi, n=14):
    c1 = hi - GOLD * (hi - lo)
    c2 = lo + GOLD * (hi - lo)
    f1, f2 = f(c1), f(c2)
    for _ in range(n):
        if f1 < f2:
            hi, c2, f2 = c2, c1, f1
            c1 = hi - GOLD * (hi - lo)
            f1 = f(c1)
        else:
            lo, c1, f1 = c1, c2, f2
            c2 = lo + GOLD * (hi - lo)
            f2 = f(c2)
    return 0.5 * (lo + hi)


class Fit:
    """Pre-projected search for one source."""

    def __init__(self, d):
        self.t, self.psi, self.r = d['t'], d['psi'], d['r']
        self.sig, self.X, self.K = d['sig'], d['X'], d['K']
        self.w = 1.0 / np.asarray(self.sig, dtype=float) ** 2
        self.chi2_null = float(np.sum(self.w * self.r * self.r))
        self.dof0 = len(self.t)
        self._cache = {}

    def cols(self, P_yr, e, M0):
        key = (round(P_yr, 8), round(e, 6), round(M0, 6))
        c = self._cache.get(key)
        if c is None:
            c = project(orbit_cols(P_yr, e, M0, self.t, self.psi),
                        self.X, self.K)
            if len(self._cache) > 40000:
                self._cache.clear()
            self._cache[key] = c
        return c

    def chi2(self, P_yr, e, M0):
        E = self.cols(P_yr, e, M0)
        c, p = _wls(E, self.r, self.w)
        return c, p

    def refine_m0(self, P_yr, e, n_coarse=16, n_gold=14):
        if e < 1e-9:
            c, p = self.chi2(P_yr, e, 0.0)
            return c, 0.0, p
        m0s = np.linspace(0, 2 * np.pi, n_coarse, endpoint=False)
        cs = np.array([self.chi2(P_yr, e, m)[0] for m in m0s])
        k = int(np.argmin(cs))
        lo, hi = m0s[(k - 1) % n_coarse], m0s[(k + 1) % n_coarse]
        if hi < lo:
            hi += 2 * np.pi
        M0 = _golden(lambda x: self.chi2(P_yr, e, x % (2 * np.pi))[0],
                     lo, hi, n_gold) % (2 * np.pi)
        c, p = self.chi2(P_yr, e, M0)
        return c, M0, p

    def refine_em(self, P_yr, e0, M0_0, n_alt=4, n_gold=14):
        e, M0 = e0, M0_0 % (2 * np.pi)
        for _ in range(n_alt):
            lo, hi = max(0.0, e - 0.15), min(0.945, e + 0.15)
            if hi - lo > 1e-5:
                e = _golden(lambda x: self.chi2(P_yr, x, M0)[0], lo, hi, n_gold)
            M0 = _golden(lambda x: self.chi2(P_yr, e, x % (2 * np.pi))[0],
                         M0 - 2 * np.pi / 16, M0 + 2 * np.pi / 16,
                         n_gold) % (2 * np.pi)
        c, p = self.chi2(P_yr, e, M0)
        return c, e, M0, p

    def search(self, P_grid=None, eccs=None):
        if P_grid is None:
            P_grid = period_grid()
        if eccs is None:
            eccs = np.array([0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9])
        cells = []
        for P in P_grid:
            for e in eccs:
                c, M0, p = self.refine_m0(P, e)
                cells.append((c, P, e, M0))
        cells.sort(key=lambda z: z[0])
        best = (np.inf, None)
        for c0, P, e, M0 in cells[:12]:
            c, er, M0r, p = self.refine_em(P, e, M0)
            if c < best[0]:
                best = (c, dict(P=P, e=er, M0=M0r, p=p))

        def chiP(x):
            return self.refine_em(x, best[1]['e'], best[1]['M0'],
                                  n_alt=2, n_gold=10)[0]
        Pn = _golden(chiP, best[1]['P'] * 0.97, best[1]['P'] * 1.03, 12)
        c, er, M0r, p = self.refine_em(Pn, best[1]['e'], best[1]['M0'])
        if c < best[0]:
            best = (c, dict(P=Pn, e=er, M0=M0r, p=p))
        b = best[1]
        A, F, B, G = b['p']
        return dict(P=b['P'], e=b['e'], M0=b['M0'], p=b['p'],
                    a0=a0_from_AG(A, F, B, G),
                    chi2=best[0], dchi2=self.chi2_null - best[0],
                    chi2_null=self.chi2_null, n=self.dof0)


def load(sid, prerelease=False):
    return Fit(residuals(sid, prerelease=prerelease))
