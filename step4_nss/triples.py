#!/usr/bin/env python3
"""Hierarchical triples in Gaia DR4: an eclipsing binary inside a much longer Gaia orbit, confirmed when
the TESS eclipse times follow the light-travel delay predicted by that orbit (the test that showed
HD 245040 to be a triple).

  triples.py select              -> data/nss/triples/candidates.csv (EB solution + orbit >= 5x longer)
  triples.py tess <sid> [P_in]   -> timing and light-travel fit for one source (P_in to override Gaia's)
  triples.py run [N] [W] [kinds] -> the N best-ranked candidates -> data/nss/triples/ltte.jsonl
  triples.py catalog             -> grades, jackknife, DR3 parameters, catalogue matches -> data/nss/triples/catalog.csv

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


VARI_SQL = ("SELECT v.source_id, v.frequency, v.global_ranking, n.solution_type, n.period, n.significance "
            "FROM gaiadr4.vari_eclipsing_binary AS v JOIN gaiadr4.nss_two_body_orbit AS n ON n.source_id = v.source_id "
            "WHERE n.solution_type IN ('Orbital','OrbitalAlternative','AstroSpectroSB1','SB1') AND n.period * v.frequency > 5")


def tap_async(query, out, tries=60):
    """Run an ADQL query as an asynchronous job of the Gaia archive (no row limit) and save the CSV result to out."""
    import time
    import urllib.parse
    import urllib.request
    base = 'https://gea.esac.esa.int/tap-server/tap/async'
    for _ in range(tries):                    # the archive is often overloaded right after a release
        try:
            body = urllib.parse.urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', PHASE='RUN', MAXREC=5000000,
                                               QUERY=query)).encode()
            job = urllib.request.urlopen(urllib.request.Request(base, body), timeout=120).geturl()
            for _ in range(1440):
                phase = urllib.request.urlopen(job + '/phase', timeout=60).read().decode().strip()
                if phase in ('COMPLETED', 'ERROR', 'ABORTED'):
                    break
                time.sleep(10)
            if phase == 'COMPLETED':
                Path(out).write_bytes(urllib.request.urlopen(job + '/results/result', timeout=900).read())
                return out
        except Exception as exc:
            print('Gaia archive not answering, retrying:', str(exc)[:120], flush=True)
        time.sleep(120)
    raise RuntimeError('Gaia archive query failed')


def select():
    o = orbits()
    eb = o[o.solution_type.str.startswith('Eclipsing')][['source_id', 'period']].rename(columns={'period': 'P_in'})
    out = o[o.solution_type.isin(OUTER)].sort_values('significance', ascending=False).drop_duplicates('source_id')
    eb = eb.drop_duplicates('source_id').assign(route='nss_eb')
    if not (OUT / 'vari_orbit.csv').exists():
        tap_async(VARI_SQL, OUT / 'vari_orbit.csv')
    v = pd.read_csv(OUT / 'vari_orbit.csv')                     # Gaia vari_eclipsing_binary x NSS orbits (see VARI_SQL)
    v = v.drop_duplicates('source_id').assign(P_in=1 / v.frequency, route='vari_eb')[['source_id', 'P_in', 'route']]
    eb = pd.concat([eb, v[~v.source_id.isin(eb.source_id)]])
    c = eb.merge(out, on='source_id')
    c = with_delay(c[c.period / c.P_in > 5].copy())
    pos = o.dropna(subset=['ra']).drop_duplicates('source_id').set_index('source_id')[['ra', 'dec']]
    c[['ra', 'dec']] = pos.reindex(c.source_id).values           # SB1 and EB rows carry no position
    miss = c.source_id[c.ra.isna()].tolist()
    if miss:                                                     # positions from gaia_source, by POST
        import io
        import subprocess
        q = 'SELECT source_id, ra, dec FROM gaiadr4.gaia_source WHERE source_id IN (' + ','.join(map(str, miss)) + ')'
        txt = subprocess.run(['curl', '-sS', '-m', '600', 'https://gea.esac.esa.int/tap-server/tap/sync', '--data-urlencode',
                              'REQUEST=doQuery', '--data-urlencode', 'LANG=ADQL', '--data-urlencode', 'FORMAT=csv',
                              '--data-urlencode', 'QUERY=' + q], capture_output=True, text=True).stdout
        g = pd.read_csv(io.StringIO(txt)).set_index('source_id')
        m = c.source_id.isin(g.index)
        c.loc[m, ['ra', 'dec']] = g.loc[c.source_id[m], ['ra', 'dec']].values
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
        import time
        rows, js = [], None
        for k in range(4):                     # both services are shared and sometimes refuse bursts
            txt = _get(f'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=IV/39/tic82&-c={ra}+{dec}&-c.rs=10'
                       '&-out=TIC&-out.add=_r&-sort=_r') or b''
            rows = rows or [l.split('\t') for l in txt.decode().splitlines() if l and not l.startswith(('#', '-', '_', 'arcsec'))]
            js = js or _get(f'https://mast.stsci.edu/tesscut/api/v0.1/sector?ra={ra}&dec={dec}&radius=0.1m')
            if rows and js:
                break
            time.sleep(20 * (k + 1))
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
            out.append((f"S{sec}/{'qlp' if 'qlp' in f.name else 'spoc'}", t[m], y[m] / np.nanmedian(y[m])))
    return out


def detrend(t, y, P):
    """Divide by a running median over max(1 d, 2 P): removes slow trends, keeps the eclipses."""
    w = max(1.0, 2 * P)
    k = np.searchsorted(t, t - w / 2), np.searchsorted(t, t + w / 2)
    return y / np.array([np.median(y[a:b]) for a, b in zip(*k)])


def timing(segs, P, nbin=400):
    """Template from all data folded at P, then one delay per continuous chunk (gaps > 1 d).
    segs: (label, t, flux). Returns the delays (with chunk bounds and label), the eclipse depth and the number of
    chunks dropped because the best shift sat on the edge of the search grid."""
    t = np.concatenate([s[1] for s in segs]); y = np.concatenate([s[2] for s in segs])
    ph0 = t % P / P
    edges = np.linspace(0, 1, nbin + 1); idx = np.digitize(ph0, edges) - 1
    tpl = np.array([np.median(y[idx == k]) if np.any(idx == k) else 1.0 for k in range(nbin)])
    tpl = np.convolve(np.r_[tpl[-2:], tpl, tpl[:2]], np.ones(5) / 5, 'valid')
    depth = 1 - tpl.min()
    model = lambda tt: np.interp(tt % P / P, (edges[:-1] + edges[1:]) / 2, tpl, period=1)
    rows, edge = [], 0
    for lab, tt, yy in segs:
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
                edge += 1
                continue
            sig2 = chi[k] / (len(x) - 2)
            a, b, _ = np.polyfit(grid[k - 3:k + 4], chi[k - 3:k + 4] / sig2, 2) if 3 <= k <= len(grid) - 4 else (np.nan,) * 3
            err = np.sqrt(1 / a) if a > 0 else np.nan
            rows.append(dict(t=x.mean(), dt=grid[k] if not np.isfinite(b) else -b / (2 * a), err=err, n=len(x),
                             t0=x.min(), t1=x.max(), seg=lab))
    return pd.DataFrame(rows), depth, edge


def zchunk(tm, r):
    """Light-travel term of each timing point, averaged over its chunk (a chunk can last 25 d, a sizeable part of
    a short outer orbit); plain value at the chunk mid-time when the bounds are not stored."""
    if 't0' not in tm:
        return z_days(tm.t.values, r)
    u = np.linspace(0, 1, 9)
    tt = tm.t0.values[:, None] + (tm.t1.values - tm.t0.values)[:, None] * u[None, :]
    return z_days(tt.ravel(), r).reshape(tt.shape).mean(axis=1)


def ltte_fit(tm, r):
    """Linear ephemeris vs linear + A z(t)/c (and vs a quadratic); returns A, its error scaled by the reduced chi2
    and unscaled, the chi2 of the three models and the dof."""
    t, y, w = tm.t.values, tm.dt.values, 1 / tm.err.values ** 2
    X0 = np.c_[np.ones_like(t), t - t.mean()]
    X1 = np.c_[X0, zchunk(tm, r)]
    Xq = np.c_[X0, ((t - t.mean()) / 1000) ** 2]
    out = {}
    for name, X in (('lin', X0), ('ltte', X1), ('quad', Xq)):
        C = np.linalg.inv(X.T @ (X * w[:, None])); p = C @ X.T @ (w * y)
        out[name] = (float(np.sum(w * (y - X @ p) ** 2)), p, C)
    A, dof = out['ltte'][1][2], len(t) - 3
    sA_formal = np.sqrt(out['ltte'][2][2, 2])
    sA = sA_formal * np.sqrt(max(1.0, out['ltte'][0] / max(dof, 1)))   # error scaled by the reduced chi2
    return dict(A=A, sA=sA, sA_formal=sA_formal, chi2_lin=out['lin'][0], chi2_quad=out['quad'][0], chi2_ltte=out['ltte'][0],
                dof=dof)


def one(sid, P_in=None):
    c = pd.read_csv(OUT / 'candidates.csv')
    if sid in set(c.source_id):
        r = c[c.source_id == sid].iloc[0]
    else:                                   # not a candidate (e.g. HD 245040, no Gaia EB solution): its outer orbit
        o = orbits(ds.field('source_id') == sid)
        r = with_delay(o[o.solution_type.isin(OUTER)].sort_values('significance').tail(1).copy()).iloc[0]
        r['P_in'] = np.nan
    P = P_in or r.P_in
    segs = [(lab, t, detrend(t, y, P)) for lab, t, y in lightcurves(sid, r.ra, r.dec)]
    if not segs:
        return dict(source_id=sid, n_chunks=0)
    tm, depth, edge = timing(segs, P)
    if tm.empty:
        return dict(source_id=sid, n_chunks=0, n_edge=edge, error='no usable TESS chunk')
    tm = tm[np.isfinite(tm.err)]
    res = dict(source_id=sid, P_in=P, P_out=r.period, solution_type=r.solution_type, ltte_min=r.ltte_min,
               n_chunks=len(tm), n_edge=edge, depth=depth, span_d=np.ptp(tm.t) if len(tm) else 0)
    if len(tm) >= 4:
        res.update(ltte_fit(tm, r))
    (OUT / 'timing').mkdir(exist_ok=True)
    tm.to_csv(OUT / 'timing' / f'{sid}.csv', index=False)
    return res


def plot(ids, path):
    """One panel per source: eclipse delays (min) and the fitted light-travel curve of the Gaia orbit."""
    import json
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    c = pd.read_csv(OUT / 'candidates.csv').set_index('source_id')
    res = {json.loads(l)['source_id']: json.loads(l) for l in open(OUT / 'ltte.jsonl')}
    n = len(ids); cols = 3; rows = -(-n // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(15, 3.2 * rows), squeeze=False)
    for ax, sid in zip(axs.flat, ids):
        r, tm = c.loc[sid], pd.read_csv(OUT / 'timing' / f'{sid}.csv').dropna()
        t, y, w = tm.t.values, tm.dt.values, 1 / tm.err.values ** 2
        X = np.c_[np.ones_like(t), t - t.mean(), zchunk(tm, r)]
        p = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
        tt = np.linspace(t.min() - 30, t.max() + 30, 3000)
        base = p[0] + p[1] * (t - t.mean())
        ax.errorbar(t, (y - base) * 1440, tm.err * 1440, fmt='o', ms=4, color='k')
        ax.plot(tt, p[2] * z_days(tt, r) * 1440, color='tab:blue')
        ax.set_title(f"{sid}  P_in={r.P_in:.3f} d  P_out={r.period:.0f} d  A={res[sid]['A']:.2f}", fontsize=9)
        ax.set_ylabel('O-C (min)')
    for ax in axs.flat[n:]:
        ax.axis('off')
    plt.tight_layout(); plt.savefig(path, dpi=80)


CATS = {'VSX': 'B/vsx/vsx', 'MSC': 'J/ApJS/235/6', 'WDS': 'B/wds/wds', 'SB9': 'B/sb9/main', 'Prsa22': 'J/ApJS/258/16',
        'Kostov25': 'J/ApJS/279/50', 'Czavalinga23': 'J/A+A/670/A75', 'Borkovits16': 'J/MNRAS/455/4136',
        'Hajdu19': 'J/MNRAS/485/2562', 'Kostov22': 'J/ApJS/259/66'}


def graded(d, c, shift=0.0, series=None):
    """Strong light-travel detections among fitted rows d, with epoch groups, outer-phase coverage, a jackknife over
    epoch groups, masses and grade. c: candidates indexed by source_id; shift moves each Gaia periastron by that
    fraction of the period (null test); series: timing tables by source_id when they differ from the files (injection)."""
    d = d[d.A.notna()].copy()
    d['dq'], d['red'], d['Asig'] = d.chi2_quad - d.chi2_ltte, d.chi2_ltte / d.dof.clip(lower=1), (d.A / d.sA).abs()
    d = d[(d.Asig > 5) & (d.dq > 25) & (d.red < 5) & (d.n_chunks >= 5)].copy()
    groups, cover, jk_sig, jk_dev = [], [], [], []
    for sid, A0, sF0, red0 in zip(d.source_id, d.A, d.sA_formal, d.red):
        tm = (series[sid] if series is not None else pd.read_csv(OUT / 'timing' / f'{sid}.csv')).dropna().sort_values('t')
        r = c.loc[sid].copy()
        r['t_periastron'] += shift * r.period
        grp = np.r_[0, np.cumsum(np.diff(tm.t.values) > 150)]
        groups.append(int(grp[-1]) + 1)
        cover.append(len(set((((tm.t - (GAIA_T0 + r.t_periastron)) / r.period) % 1 * 10).astype(int))) / 10)
        fits = [ltte_fit(tm[grp != k], r) for k in range(grp[-1] + 1) if (grp != k).sum() >= 4]
        untestable = len(fits) < grp[-1] + 1                     # a group whose removal leaves < 4 points counts as a failure
        jk_sig.append(0.0 if untestable else min((abs(f['A']) / f['sA'] for f in fits), default=0.0))  # weakest without one group
        # nested least squares: var(A_sub - A_full) = var_sub - var_full (formal), scaled by the full fit's reduced chi2
        jk_dev.append(max((abs(f['A'] - A0) / np.sqrt(max(f['sA_formal'] ** 2 - sF0 ** 2, 1e-30) * max(1.0, red0))
                           for f in fits), default=np.inf))
    d['groups'], d['cover'], d['jk_min_sig'], d['jk_max_dev'] = groups, cover, jk_sig, jk_dev
    d['robust'] = (d.jk_min_sig > 3) & (d.jk_max_dev < 3)
    spec = d.solution_type.isin(['AstroSpectroSB1', 'SB1'])
    A = d.A.abs()
    o = c.loc[d.source_id]
    fM = 1.0361e-7 * (1 - o.eccentricity.values ** 2) ** 1.5 * o.semi_amplitude_primary.values ** 3 * o.period.values
    d['M_EB_sin3i'] = np.where(spec, fM * (1 + A) ** 2, np.nan)
    d['M1_sin3i'] = A * d.M_EB_sin3i
    a_eb = A.values * o.semi_major_axis.values / o.parallax.values     # au: inner pair's own orbit, from the photocentre orbit
    d['a_EB_au'] = np.where(spec, np.nan, a_eb)
    d['f_EB'] = d.a_EB_au ** 3 / (o.period.values / 365.25) ** 2           # = M3^3 / M_tot^2 (Msun), no sin i
    plausible = np.where(spec, d.M1_sin3i < 6, A.between(0.3, 3))
    d['plausible'] = plausible
    d['grade'] = np.where(~plausible | (d.groups < 3), 'C', np.where((d.groups >= 4) & (d.cover >= 0.4) & (d.red < 3), 'A', 'B'))
    return d


def dr3_params(ids):
    """Gaia DR3 Teff (GSP-Phot, ESP-HS), G, BP-RP and parallax of the given sources (cached)."""
    import io
    import urllib.parse
    f = OUT / 'dr3_params.csv'
    have = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=['source_id'])
    todo = [s for s in ids if s not in set(have.source_id)]
    for i in range(0, len(todo), 160):
        q = ('SELECT a.source_id, a.teff_gspphot, a.teff_esphs, a.spectraltype_esphs, g.phot_g_mean_mag, g.bp_rp, g.parallax '
             'FROM gaiadr3.gaia_source AS g LEFT JOIN gaiadr3.astrophysical_parameters AS a USING (source_id) '
             f'WHERE g.source_id IN ({",".join(map(str, todo[i:i + 160]))})')
        body = urllib.parse.urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=q)).encode()
        import urllib.request
        txt = urllib.request.urlopen('https://gea.esac.esa.int/tap-server/tap/sync', body, timeout=300).read().decode()
        have = pd.concat([have, pd.read_csv(io.StringIO(txt))])
    have.to_csv(f, index=False)
    return have[have.source_id.isin(set(ids))].rename(columns={'parallax': 'parallax_dr3'})


def catalog(workers=6):
    """Grade every fitted source, keep the confirmed triples, cross-match them with known catalogues.
    -> data/nss/triples/catalog.csv (one row per confirmed triple)."""
    import json
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    rows = {}
    for line in open(OUT / 'ltte.jsonl'):
        r = json.loads(line)
        rows[r['source_id']] = r                  # last attempt wins
    c = pd.read_csv(OUT / 'candidates.csv').set_index('source_id')
    d = graded(pd.DataFrame(rows.values()), c)
    d[['ra', 'dec']] = c.loc[d.source_id, ['ra', 'dec']].values
    d = d.merge(dr3_params(d.source_id), on='source_id', how='left')
    d['oba'] = (d.teff_gspphot >= 7500) | (d.teff_esphs >= 7500)   # the Teff cut of the Gaia DR4 OBA triple candidates

    def cone(job):
        sid, ra, dec, k = job
        url = (f'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source={CATS[k].replace("+", "%2B")}&-c={ra}+{dec}'
               f'&-c.rs={10 if k == "WDS" else 5}&-out.max=2&-out.add=_r')
        txt = ''
        for _ in range(3):
            txt = subprocess.run(['curl', '-s', '-m', '60', url], capture_output=True, text=True).stdout
            if txt:
                break
        lines = [x for x in txt.splitlines() if x and not x.startswith('#')]
        out = {'source_id': sid, k: (len(lines) > 3) if txt else None}
        if k == 'VSX' and len(lines) > 3:
            out['vsx_name'] = lines[3].split('\t')[2].strip()
        return out
    cache = OUT / 'xmatch.csv'                         # catalogue matches do not change: query each (source, catalogue) once
    x = (pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=['source_id'])).set_index('source_id')
    x = x.reindex(sorted(set(x.index) | set(d.source_id)))
    jobs = [(r.source_id, r.ra, r.dec, k) for r in d.itertuples() for k in CATS
            if k not in x.columns or pd.isna(x.at[r.source_id, k])]
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(cone, jobs):
            for col, v in res.items():
                if col != 'source_id':
                    x.loc[res['source_id'], col] = v
    x.rename_axis('source_id').reset_index().to_csv(cache, index=False)
    d = d.merge(x.rename_axis('source_id').reset_index(), on='source_id', how='left')
    multi = ['MSC', 'WDS', 'SB9', 'Czavalinga23', 'Borkovits16', 'Hajdu19', 'Kostov22']     # any catalogue of multiple stars
    d['known_triple'] = d[multi].fillna(False).astype(bool).any(axis=1)
    d.to_csv(OUT / 'catalog.csv', index=False)
    print(f"{len(d)} confirmed (grades: {d.grade.value_counts().to_dict()}); already known as multiple: {int(d.known_triple.sum())}")


def _job(sid):
    try:
        return one(sid)
    except Exception as exc:
        return dict(source_id=sid, error=f'{type(exc).__name__}: {exc}'[:200])


def run(n, workers, kinds=('AstroSpectroSB1', 'SB1')):
    """The n candidates with a spectroscopic outer orbit and the largest predicted delay, in parallel."""
    from concurrent.futures import ProcessPoolExecutor
    c = pd.read_csv(OUT / 'candidates.csv')
    spec = c.solution_type.isin(['AstroSpectroSB1', 'SB1'])
    keep = c.solution_type.isin(kinds) & np.where(spec, c.ltte_min.between(0.5, 120), c.ltte_min.between(2, 60))
    c = c[keep].assign(spec=spec[keep]).sort_values(['spec', 'ltte_min'], ascending=[False, False]).head(n)
    import json
    res_file = OUT / 'ltte.jsonl'
    done = {json.loads(l)['source_id'] for l in open(res_file) if '"error"' not in l} if res_file.exists() else set()

    with ProcessPoolExecutor(workers) as ex:              # the timing is CPU-bound: processes, not threads
        for k, res in enumerate(ex.map(_job, [s for s in c.source_id if s not in done], chunksize=4), 1):
            with open(res_file, 'a') as fh:
                fh.write(json.dumps({k: (v.item() if hasattr(v, 'item') else v) for k, v in res.items()}) + '\n')
            print(k, res.get('source_id'), res.get('A'), res.get('error', ''), flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'select':
        select()
    elif cmd == 'tess':
        print(one(int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else None))
    elif cmd == 'catalog':
        catalog()
    elif cmd == 'run':                       # run [N] [W] [kinds,comma-separated]
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 300, int(sys.argv[3]) if len(sys.argv) > 3 else 6,
            tuple(sys.argv[4].split(',')) if len(sys.argv) > 4 else ('AstroSpectroSB1', 'SB1'))
