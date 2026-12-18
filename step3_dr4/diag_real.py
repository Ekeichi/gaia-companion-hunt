#!/usr/bin/env python3
"""Missing model term, or real systematics?  Clean single-pass diagnostic."""
import sys
import numpy as np
from astropy.table import Table

sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H

T = Table.read(str(H.PRERELEASE), format='votable')
COUNTS = np.array([len(np.atleast_1d(T['obs_time_tcb'][i])) for i in range(len(T))])
GRP = np.repeat(np.arange(len(T)), COUNTS)
SROW = np.asarray(T['source_id'])
COLS = ['obs_time_tcb', 'scan_pos_angle', 'parallax_factor_al', 'centroid_pos_al',
        'centroid_pos_error_al', 'used_by_agis_al', 'zeta', 'g_mag']


def _fl(col, rows):
    parts = []
    for i in rows:
        x = col[i]
        a = np.atleast_1d(np.asarray(x, dtype=float)) if not np.ma.isMaskedArray(x) \
            else np.atleast_1d(x.astype(float))
        parts.append(np.ma.filled(a, np.nan))
    return np.concatenate(parts)


def load_source(sid, gate=True):
    rows = np.where(SROW == sid)[0]
    ns = np.concatenate([np.atleast_1d(np.ma.filled(
        np.asarray(T['obs_time_tcb'][i], dtype=float), np.nan)) for i in rows])
    jd = H.GAIA_EPOCH_ORIGIN_JD + ns / (86400.0 * 1e9)
    d = dict(t=(jd - H.GAIA_EPOCH_JD) / H.DAYS_PER_YEAR,
             psi=np.radians(_fl(T['scan_pos_angle'], rows)),
             pfac=np.repeat(np.asarray(T['parallax_factor_al'], dtype=float)[rows],
                            COUNTS[rows]),
             al=_fl(T['centroid_pos_al'], rows),
             sig=_fl(T['centroid_pos_error_al'], rows),
             used=_fl(T['used_by_agis_al'], rows),
             zeta=_fl(T['zeta'], rows),
             transit=np.concatenate([np.full(COUNTS[i], i) for i in rows]),
             gmag=float(np.nanmedian(np.repeat(
                 np.asarray(T['g_mag'], dtype=float)[rows], COUNTS[rows]))))
    m = np.isfinite(d['t']) & np.isfinite(d['psi']) & np.isfinite(d['pfac']) \
        & np.isfinite(d['al']) & np.isfinite(d['sig']) & (d['sig'] > 0)
    if gate:
        m &= d['used'] > 0.5
    o = np.argsort(d['t'][m])
    return {k: (v[m][o] if isinstance(v, np.ndarray) and len(v) == len(m) else v)
            for k, v in d.items()}


def fit(t, psi, pfac, y, sig, extra=None):
    D = H.astro_columns(t, psi, pfac)
    if extra is not None:
        D = np.column_stack([D, extra])
    chi2, p = H.wls_chi2(D, y, 1.0 / sig**2)
    return chi2, p, D


BAD = [3937211745905473024, 4318465066420528000, 1457486023639239296]
GOOD = [435469040545191680, 2309425390592896, 60730287810150016]

print("=== columns we are NOT using (from the VOTable) ===")
for c in ('zeta', 'ac_rate', 'mu', 'source_dist_to_last_ci', 'sub_pixel_coord'):
    if c in T.colnames:
        print(f"   {c:22s} unit={str(T[c].unit):<8} {T[c].description}")

for tag, sids in (("SUSPECT (pass the threshold)", BAD), ("CLEAN", GOOD)):
    print("\n" + "=" * 96)
    print(tag)
    print("=" * 96)
    for sid in sids:
        d = load_source(sid)
        t, psi, pfac, y, sig = d['t'], d['psi'], d['pfac'], d['al'], d['sig']
        n = len(y)
        c0, p0, D0 = fit(t, psi, pfac, y, sig)
        r = (y - D0 @ p0) / sig
        print(f"\n{sid}  G={d['gmag']:.2f}  N={n}  sig_med={np.median(sig):.4f} mas")
        print(f"   5-param                 chi2/dof = {c0/(n-5):12.2f}   rms/sig={np.std(r):9.2f}")
        print(f"      fitted plx={p0[2]:9.4f} mas  pm=({p0[3]:8.3f},{p0[4]:8.3f}) mas/yr")
        # + zeta
        z = d['zeta']
        if np.isfinite(z).all() and np.std(z) > 0:
            cz, pz, _ = fit(t, psi, pfac, y, sig, extra=z)
            print(f"   + zeta (std={np.std(z):.4f})       chi2/dof = {cz/(n-6):12.2f}"
                  f"   ratio to 5-param = {cz/c0:8.4f}")
        # + per-transit offset
        tid = np.unique(d['transit'])
        if len(tid) < n:
            M = np.zeros((n, len(tid)))
            inv = {v: i for i, v in enumerate(tid)}
            for i, v in enumerate(d['transit']):
                M[i, inv[v]] = 1.0
            cpt, _ = H.wls_chi2(np.column_stack([D0, M[:, 1:]]), y, 1.0 / sig**2)
            print(f"   + per-transit offset   chi2/dof = "
                  f"{cpt/(n-5-(len(tid)-1)):12.2f}   ratio to 5-param = {cpt/c0:8.4f}")
        # structure
        rb = r
        bi = np.digitize(np.mod(np.degrees(psi), 360), np.arange(0, 361, 45)) - 1
        m1 = [rb[bi == b].mean() if (bi == b).sum() > 2 else np.nan for b in range(8)]
        q1 = [rb[bi == b].std() if (bi == b).sum() > 2 else np.nan for b in range(8)]
        print("   r vs scan angle  mean " + "".join(f"{v:>7.2f}" for v in m1))
        print("                    rms  " + "".join(f"{v:>7.2f}" for v in q1))
        nt = 8
        e = np.linspace(0, n, nt + 1).astype(int)
        m2 = [rb[e[i]:e[i + 1]].mean() for i in range(nt)]
        q2 = [rb[e[i]:e[i + 1]].std() for i in range(nt)]
        print("   r vs time        mean " + "".join(f"{v:>7.2f}" for v in m2))
        print("                    rms  " + "".join(f"{v:>7.2f}" for v in q2))
        if rb.std() > 0:
            print(f"   lag-1 autocorr = {np.corrcoef(rb[:-1], rb[1:])[0,1]:+.3f}")

print("""
================================================================================
HOW TO READ THIS
================================================================================
  * `+ per-transit offset` is the decisive test.  If a free constant per transit
    absorbs most of the chi2 (ratio << 1), the excess is an epoch-to-epoch
    zero-point problem, NOT orbital motion.  A real companion cannot be absorbed
    by a per-transit offset.
  * `+ zeta` tests whether a real DR4 column we ignore explains the excess.
  * Large, STRUCTURED means vs scan angle with a flat rms = missing physics.
  * Large rms in a few bins only = bad error bars or a few epochs.
  * lag-1 autocorrelation far from 0 = correlated residuals = white-noise null
    invalid.
""")
