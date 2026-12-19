#!/usr/bin/env python3
"""Hierarchical triples in Gaia DR4: an eclipsing binary inside a much longer Gaia orbit, confirmed when
the TESS eclipse times follow the light-travel delay predicted by that orbit (the test that showed
HD 245040 to be a triple).

  triples.py select              -> data/nss/triples/candidates.csv (EB solution + orbit >= 5x longer)
  triples.py tess <sid> [P_in]   -> timing and light-travel fit for one source (P_in to override Gaia's)
  triples.py run [N] [W]         -> the N best-ranked candidates -> data/nss/triples/ltte.csv

Model of the eclipse delays: c0 + c1 t + A z(t)/c, with z(t) the line-of-sight position of the Gaia
primary on its orbit, all orbital elements fixed to Gaia. A ~ +1 if the eclipsing pair is the Gaia
primary, A = -M1/M_pair if it is the companion (HD 245040: -0.85). For astrometric-only orbits the
sign of z is undetermined (node ambiguity), so only |A| is meaningful there.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
NSS = ROOT / 'data' / 'nss'
OUT = NSS / 'triples'
LTD = 499.004784 / 86400               # light time for 1 au, in days
GAIA_T0 = 2457936.875 - 2457000        # t_periastron origin of Gaia DR4 orbits (J2017.5), in BTJD
OUTER = ['AstroSpectroSB1', 'SB1', 'Orbital', 'OrbitalAlternative']
warnings.filterwarnings('ignore')


ORBIT_COLS = ['source_id', 'ra', 'dec', 'solution_type', 'period', 't_periastron', 'eccentricity', 'arg_periastron', 'inclination',
              'semi_major_axis', 'semi_amplitude_primary', 'parallax', 'significance']


def orbits(filt=None):
    return ds.dataset(NSS / 'NssTwoBodyOrbit', format='parquet').to_table(columns=ORBIT_COLS, filter=filt).to_pandas()


def with_delay(c):
    """a1 sin i (au) of the Gaia primary and the matching light-travel semi-amplitude (min)."""
    sini = np.sin(np.radians(c.inclination.fillna(90)))
    a1sini_rv = c.semi_amplitude_primary * c.period * 86400 * np.sqrt(1 - c.eccentricity ** 2) / (2 * np.pi) / 1.495978707e8
    c['a1sini_au'] = np.where(c.semi_amplitude_primary.notna(), a1sini_rv, c.semi_major_axis / c.parallax * sini)
    c['ltte_min'] = c.a1sini_au * LTD * 1440
    return c


def select():
    o = orbits()
    eb = o[o.solution_type.str.startswith('Eclipsing')][['source_id', 'period']].rename(columns={'period': 'P_in'})
    out = o[o.solution_type.isin(OUTER)].sort_values('significance', ascending=False).drop_duplicates('source_id')
    c = eb.drop_duplicates('source_id').merge(out, on='source_id')
    c = with_delay(c[c.period / c.P_in > 5].copy())
    OUT.mkdir(parents=True, exist_ok=True)
    c.sort_values('ltte_min', ascending=False).to_csv(OUT / 'candidates.csv', index=False)
    print(f'{len(c)} candidates; delay semi-amplitude > 1 min: {(c.ltte_min > 1).sum()}, > 5 min: {(c.ltte_min > 5).sum()}')


def z_days(t, r):
    """Line-of-sight position / c (days) of the Gaia primary, for the orbit row r; t in BTJD."""
    M = 2 * np.pi * (t - (GAIA_T0 + r.t_periastron)) / r.period
    E = M.copy()
    for _ in range(40):
        E = E - (E - r.eccentricity * np.sin(E) - M) / (1 - r.eccentricity * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + r.eccentricity) * np.sin(E / 2), np.sqrt(1 - r.eccentricity) * np.cos(E / 2))
    w = np.radians(r.arg_periastron)
    return r.a1sini_au * LTD * (1 - r.eccentricity ** 2) / (1 + r.eccentricity * np.cos(nu)) * np.sin(w + nu)


S3 = 'https://stpubdata.s3.amazonaws.com/mast/hlsp'      # public AWS copy of MAST: parallel downloads are fast


def _get(url, timeout=300, tries=3):
    """Bytes of url, None if it does not exist (404) or keeps failing."""
    import time
    import urllib.error
    import urllib.request
    for k in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=timeout).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
        except Exception:
            pass
        time.sleep(5 * (k + 1))
    return None


def lightcurves(sid, ra, dec):
    """TESS-SPOC (else QLP) light curve of every sector that observed the star: list of (label, t, flux)."""
    import json
    from concurrent.futures import ThreadPoolExecutor
    d = OUT / 'lc' / str(sid)
    if not (d / 'done').exists():
        d.mkdir(parents=True, exist_ok=True)
        txt = _get(f'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=IV/39/tic82&-c={ra}+{dec}&-c.rs=5'
                   '&-out=TIC&-out.add=_r&-sort=_r') or b''
        rows = [l.split('\t') for l in txt.decode().splitlines() if l and not l.startswith(('#', '-', '_', 'arcsec'))]
        js = _get(f'https://mast.stsci.edu/tesscut/api/v0.1/sector?ra={ra}&dec={dec}&radius=0.1m')
        if not rows or js is None:
            raise RuntimeError('TIC or sector lookup failed')
        tic = f'{int(rows[0][1]):016d}'
        path = '/'.join(tic[i:i + 4] for i in range(0, 16, 4))

        def fetch(sec):
            for name, url in ((f'spoc_s{sec:04d}.fits', f'{S3}/tess-spoc/s{sec:04d}/target/{path}/hlsp_tess-spoc_tess_phot_{tic}-s{sec:04d}_tess_v1_lc.fits'),
                              (f'qlp_s{sec:04d}.fits', f'{S3}/qlp/s{sec:04d}/{path}/hlsp_qlp_tess_ffi_s{sec:04d}-{tic}_tess_v01_llc.fits')):
                data = _get(url)
                if data:
                    (d / name).write_bytes(data)
                    return
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(fetch, sorted({int(r['sector']) for r in json.loads(js)['results']})))
        (d / 'done').write_text(tic)
    out, seen = [], set()
    for f in sorted(d.glob('*.fits'), key=lambda f: 'qlp' in f.name):    # SPOC first, QLP only for missing sectors
        h = fits.open(f)
        data, sec = h[1].data, h[0].header.get('SECTOR')
        if sec in seen:
            continue
        col = next((c for c in ('PDCSAP_FLUX', 'KSPSAP_FLUX', 'DET_FLUX', 'SAP_FLUX') if c in data.names), None)
        if col is None:
            continue
        t, y, q = data['TIME'], data[col].astype(float), data['QUALITY']
        m = np.isfinite(t) & np.isfinite(y) & (q == 0)
        if m.sum() > 100:
            seen.add(sec)
            out.append((f'S{sec}', t[m], y[m] / np.nanmedian(y[m])))
    return out


def detrend(t, y, P):
    """Divide by a running median over max(1 d, 2 P): removes slow trends, keeps the eclipses."""
    w = max(1.0, 2 * P)
    k = np.searchsorted(t, t - w / 2), np.searchsorted(t, t + w / 2)
    return y / np.array([np.median(y[a:b]) for a, b in zip(*k)])


def timing(segs, P, nbin=400):
    """Template from all data folded at P, then one delay per continuous chunk (gaps > 1 d)."""
    t = np.concatenate([s[0] for s in segs]); y = np.concatenate([s[1] for s in segs])
    ph0 = t % P / P
    edges = np.linspace(0, 1, nbin + 1); idx = np.digitize(ph0, edges) - 1
    tpl = np.array([np.median(y[idx == k]) if np.any(idx == k) else 1.0 for k in range(nbin)])
    tpl = np.convolve(np.r_[tpl[-2:], tpl, tpl[:2]], np.ones(5) / 5, 'valid')
    depth = 1 - tpl.min()
    model = lambda tt: np.interp(tt % P / P, (edges[:-1] + edges[1:]) / 2, tpl, period=1)
    rows = []
    for tt, yy in segs:
        for ch in np.split(np.arange(len(tt)), np.flatnonzero(np.diff(tt) > 1) + 1):
            if len(ch) < 50 or np.ptp(tt[ch]) < 2 * P:
                continue
            x, f = tt[ch], yy[ch]
            grid = np.linspace(-min(0.05 * P, 0.03), min(0.05 * P, 0.03), 241)
            chi = []
            for dt in grid:
                mdl = model(x - dt) - 1
                s = np.dot(mdl, f - 1) / max(np.dot(mdl, mdl), 1e-30)
                chi.append(np.sum((f - 1 - s * mdl) ** 2))
            chi = np.array(chi); k = int(np.argmin(chi))
            if k in (0, len(grid) - 1):
                continue
            sig2 = chi[k] / (len(x) - 2)
            a, b, _ = np.polyfit(grid[k - 3:k + 4], chi[k - 3:k + 4] / sig2, 2) if 3 <= k <= len(grid) - 4 else (np.nan,) * 3
            err = np.sqrt(1 / a) if a > 0 else np.nan
            rows.append(dict(t=x.mean(), dt=grid[k] if not np.isfinite(b) else -b / (2 * a), err=err, n=len(x)))
    return pd.DataFrame(rows), depth


def ltte_fit(tm, r):
    """Linear ephemeris vs linear + A z(t)/c; returns A, its error, chi2 of both, dof."""
    t, y, w = tm.t.values, tm.dt.values, 1 / tm.err.values ** 2
    X0 = np.c_[np.ones_like(t), t - t.mean()]
    X1 = np.c_[X0, z_days(t, r)]
    Xq = np.c_[X0, ((t - t.mean()) / 1000) ** 2]
    out = {}
    for name, X in (('lin', X0), ('ltte', X1), ('quad', Xq)):
        C = np.linalg.inv(X.T @ (X * w[:, None])); p = C @ X.T @ (w * y)
        out[name] = (float(np.sum(w * (y - X @ p) ** 2)), p, C)
    A, dof = out['ltte'][1][2], len(t) - 3
    sA = np.sqrt(out['ltte'][2][2, 2] * max(1.0, out['ltte'][0] / max(dof, 1)))   # error scaled by the reduced chi2
    return dict(A=A, sA=sA, chi2_lin=out['lin'][0], chi2_quad=out['quad'][0], chi2_ltte=out['ltte'][0], dof=dof)


def one(sid, P_in=None):
    c = pd.read_csv(OUT / 'candidates.csv')
    if sid in set(c.source_id):
        r = c[c.source_id == sid].iloc[0]
    else:                                   # not a candidate (e.g. HD 245040, no Gaia EB solution): its outer orbit
        o = orbits(ds.field('source_id') == sid)
        r = with_delay(o[o.solution_type.isin(OUTER)].sort_values('significance').tail(1).copy()).iloc[0]
        r['P_in'] = np.nan
    P = P_in or r.P_in
    segs = [(t, detrend(t, y, P)) for _, t, y in lightcurves(sid, r.ra, r.dec)]
    if not segs:
        return dict(source_id=sid, n_chunks=0)
    tm, depth = timing(segs, P)
    res = dict(source_id=sid, P_in=P, P_out=r.period, solution_type=r.solution_type, ltte_min=r.ltte_min,
               n_chunks=len(tm), depth=depth, span_d=np.ptp(tm.t) if len(tm) else 0)
    tm = tm[np.isfinite(tm.err)]
    if len(tm) >= 4:
        res.update(ltte_fit(tm, r))
    (OUT / 'timing').mkdir(exist_ok=True)
    tm.to_csv(OUT / 'timing' / f'{sid}.csv', index=False)
    return res


def run(n, workers, kinds=('AstroSpectroSB1', 'SB1')):
    """The n candidates with a spectroscopic outer orbit and the largest predicted delay, in parallel."""
    from concurrent.futures import ThreadPoolExecutor
    c = pd.read_csv(OUT / 'candidates.csv')
    c = c[c.solution_type.isin(kinds) & c.ltte_min.between(0.5, 120)].head(n)
    done = set(pd.read_csv(OUT / 'ltte.csv').source_id) if (OUT / 'ltte.csv').exists() else set()

    def job(sid):
        try:
            return one(sid)
        except Exception as exc:
            return dict(source_id=sid, error=f'{type(exc).__name__}: {exc}'[:200])
    with ThreadPoolExecutor(workers) as ex:
        for k, res in enumerate(ex.map(job, [s for s in c.source_id if s not in done]), 1):
            pd.DataFrame([res]).to_csv(OUT / 'ltte.csv', mode='a', header=not (OUT / 'ltte.csv').exists(), index=False)
            print(k, res.get('source_id'), res.get('A'), res.get('error', ''), flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'select':
        select()
    elif cmd == 'tess':
        print(one(int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else None))
    elif cmd == 'run':
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 300, int(sys.argv[3]) if len(sys.argv) > 3 else 6)
