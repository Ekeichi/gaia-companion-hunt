"""Clean loaders for the REAL DR4 prerelease epoch astrometry. No side effects."""
import numpy as np
from astropy.table import Table
import huntlib as H

_T = Table.read(str(H.PRERELEASE), format='votable')
_COUNTS = np.array([len(np.atleast_1d(_T['obs_time_tcb'][i])) for i in range(len(_T))])
_SROW = np.asarray(_T['source_id'])
_TRANSIT = np.repeat(np.arange(len(_T)), _COUNTS)
def _fl(col, rows):
    parts = []
    for i in rows:
        x = col[i]
        a = np.atleast_1d(np.asarray(x, dtype=float)) if not np.ma.isMaskedArray(x) \
            else np.atleast_1d(x.astype(float))
        parts.append(np.ma.filled(a, np.nan))
    return np.concatenate(parts)


# `zeta` is per TRANSIT (like parallax_factor_al), not per CCD -- measured
_ZETA_ROWS = _fl(_T['zeta'], np.arange(len(_T)))
# per-source scalar
_EXCESS_ROWS = (np.asarray(_T['agis_source_excess_noise'], dtype=float)
                if 'agis_source_excess_noise' in _T.colnames
                else np.zeros(len(_T)))


def _fl(col, rows):
    parts = []
    for i in rows:
        x = col[i]
        a = np.atleast_1d(np.asarray(x, dtype=float)) if not np.ma.isMaskedArray(x) \
            else np.atleast_1d(x.astype(float))
        parts.append(np.ma.filled(a, np.nan))
    return np.concatenate(parts)


def source_ids():
    return sorted(set(_SROW.tolist()))


def load_source(sid, gate=True):
    rows = np.where(_SROW == sid)[0]
    ns = np.concatenate([np.atleast_1d(np.ma.filled(
        np.asarray(_T['obs_time_tcb'][i], dtype=float), np.nan)) for i in rows])
    jd = H.GAIA_EPOCH_ORIGIN_JD + ns / (86400.0 * 1e9)
    d = dict(
        source_id=int(sid),
        t=(jd - H.GAIA_EPOCH_JD) / H.DAYS_PER_YEAR,
        psi=np.radians(_fl(_T['scan_pos_angle'], rows)),
        pfac=np.repeat(np.asarray(_T['parallax_factor_al'], dtype=float)[rows],
                       _COUNTS[rows]),
        al=_fl(_T['centroid_pos_al'], rows),
        sig=_fl(_T['centroid_pos_error_al'], rows),
        used=_fl(_T['used_by_agis_al'], rows),
        zeta=np.repeat(_ZETA_ROWS[rows], _COUNTS[rows]),
        transit=_TRANSIT[np.isin(_TRANSIT, rows)],
        gmag=float(np.nanmedian(np.repeat(
            np.asarray(_T['g_mag'], dtype=float)[rows], _COUNTS[rows]))),
        excess=float(np.nanmedian(_EXCESS_ROWS[rows])) if 'agis_source_excess_noise'
        in _T.colnames else 0.0)
    m = np.isfinite(d['t']) & np.isfinite(d['psi']) & np.isfinite(d['pfac']) \
        & np.isfinite(d['al']) & np.isfinite(d['sig']) & (d['sig'] > 0)
    if gate:
        m &= d['used'] > 0.5
    o = np.argsort(d['t'][m])
    out = {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}
    for k in ('t', 'psi', 'pfac', 'al', 'sig', 'used', 'zeta', 'transit'):
        out[k] = d[k][m][o]
    return out


def transit_matrix(d, drop_first=True):
    tid = np.unique(d['transit'])
    inv = {v: i for i, v in enumerate(tid)}
    M = np.zeros((len(d['t']), len(tid)))
    for i, v in enumerate(d['transit']):
        M[i, inv[v]] = 1.0
    return M[:, 1:] if drop_first else M, tid


def detect_robust(t, psi, pfac, y, sig, M, grid, periods_probe=None):
    """max dchi2 where BOTH models carry a free offset per transit.

    Uses Frisch-Waugh-Lovell: residualise y and every design column on M first,
    then run the ordinary weighted search.  The delta-chi2 is identical to the
    full joint fit, but the null model no longer has to explain epoch-to-epoch
    zero-point shifts as if they were orbital motion.
    """
    n = len(y)
    w = 1.0 / sig**2
    X0 = np.column_stack([H.astro_columns(t, psi, pfac), M])
    # C = (X0^T W X0)^-1 X0^T W , precomputed once: resid(B) = B - X0 @ (C @ B)
    X0tW = X0.T * w
    C = np.linalg.solve(X0tW @ X0, X0tW)

    def resid(B):
        B = np.asarray(B, dtype=float)
        if B.ndim == 1:
            return B - X0 @ (C @ B)
        return B - X0 @ (C @ B)

    yR = resid(y)
    chi2_null = float(np.sum(yR * yR * w))
    best, bestP, bestE = np.inf, np.nan, np.nan
    s, c = np.sin(psi), np.cos(psi)
    for e in grid['eccs']:
        for M0 in grid['m0s']:
            for P in grid['periods']:
                X, Y = H.orbit_xy(P, e, M0, t)
                Dor = np.column_stack([X * s, Y * s, X * c, Y * c])
                DorR = resid(Dor)
                DtW = DorR.T * w
                A = DtW @ DorR
                try:
                    pp = np.linalg.solve(A, DtW @ yR)
                except np.linalg.LinAlgError:
                    continue
                r = yR - DorR @ pp
                c2 = float(np.sum(r * r * w))
                if c2 < best:
                    best, bestP, bestE = c2, P, e
    return chi2_null - best, dict(period=bestP, ecc=bestE), chi2_null
