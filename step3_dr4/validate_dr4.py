#!/usr/bin/env python3
"""VALIDATE ON REAL DR4: does the pipeline recover the PUBLISHED NSS orbits?

This is Claude's central request: before any hunt, show that the fitter
reproduces orbits that are already known.  The known answers come from
gaiadr4.nss_two_body_orbit (Thiele-Innes coefficients included), the data from
the DataLink epoch astrometry.

The search is BLIND: it is not told the published period, eccentricity or
amplitude.  Everything it finds comes from the periodogram.

Usage:
  validate_dr4.py scan  <n_sources> <n_workers>   # run the fit on cached files
  validate_dr4.py report                          # summarise
"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

CACHE = '/Users/antoine/gaia_hunt/dr4_epochs'
HERE = '/Users/antoine/gaia_hunt/mine'
REF_JD = 2457936.875            # J2017.5 TCB, the DR4 reference epoch


def load_dr4_epoch(path):
    """Read one DataLink EPOCH_ASTROMETRY_*.xml into the pipeline's form."""
    from astropy.table import Table
    T = Table.read(path, format='votable')
    tid = np.asarray(T['transit_id'])
    pfa = np.asarray(T['parallax_factor_al'], dtype=float)
    obst, spa = T['obs_time_tcb'], T['scan_pos_angle']
    cpa, cpe = T['centroid_pos_al'], T['centroid_pos_error_al']
    use = T['used_by_agis_al']
    t, psi, pfac, al, er, tr = [], [], [], [], [], []
    for i in range(len(T)):
        o = np.atleast_1d(np.asarray(obst[i], dtype=float))
        c = np.atleast_1d(np.asarray(cpa[i], dtype=float))
        e = np.atleast_1d(np.asarray(cpe[i], dtype=float))
        u = np.atleast_1d(np.asarray(use[i]))
        s = np.atleast_1d(np.asarray(spa[i], dtype=float))
        n = min(len(c), len(e), len(u), len(s), len(o))
        for k in range(n):
            if not u[k] or not np.isfinite(c[k]) or not np.isfinite(e[k]):
                continue
            if not (e[k] > 0):
                continue
            # obs_time_tcb is ns since J2010 (JD 2455197.5), per CCD
            jd = 2455197.5 + o[k] / 1e9 / 86400.0
            t.append((jd - REF_JD) / 365.25)
            psi.append(s[k])
            pfac.append(float(pfa[i]))
            al.append(c[k])
            er.append(e[k])
            tr.append(int(tid[i]))
    return (np.asarray(t), np.asarray(psi), np.asarray(pfac),
            np.asarray(al), np.asarray(er), np.asarray(tr))


def _work(a):
    import search2 as S
    sid, path = a
    try:
        t, psi, pfac, al, sig, tr = load_dr4_epoch(path)
        if len(t) < 100:
            return sid, None, 'too few epochs'
        r = S.search(t, psi, pfac, al, sig)
        return sid, dict(dchi2=r['dchi2'], P=r['P'] * 365.25, e=r['e'],
                         a0=r['a0'], n=len(t)), None
    except Exception as exc:
        return sid, None, f'{type(exc).__name__}: {exc}'


def scan(nmax, nworkers):
    from concurrent.futures import ProcessPoolExecutor
    import csv
    meta = {}
    with open(f'{HERE}/dr4_known.csv') as fh:
        for r in csv.DictReader(fh):
            meta[int(r['source_id'])] = r
    files = sorted(glob.glob(f'{CACHE}/EPOCH_*.xml'))
    tasks = []
    for p in files:
        sid = int(os.path.basename(p)[6:-4])
        if sid in meta:
            tasks.append((sid, p))
    tasks = tasks[:nmax]
    print(f"{len(tasks)} sources with both a cached epoch file and a "
          f"published NSS orbit", flush=True)
    out, errs = {}, {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=nworkers) as ex:
        for i, (sid, res, err) in enumerate(ex.map(_work, tasks, chunksize=1), 1):
            if res:
                out[sid] = res
            else:
                errs[sid] = err
            if i % 25 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(tasks)}  {el:.0f}s  "
                      f"({i/max(el,1e-9):.2f}/s, "
                      f"reste ~{(len(tasks)-i)/max(i/max(el,1e-9),1e-9)/60:.0f} min)",
                      flush=True)
    with open(f'{HERE}/dr4_validation.pkl', 'wb') as fh:
        pickle.dump(dict(results=out, errors=errs), fh)
    print(f"done: {len(out)} ok, {len(errs)} failed, {time.time()-t0:.0f}s")
    for s, e in list(errs.items())[:5]:
        print("   ERR", s, e)


def report(csv_tag=''):
    import csv
    meta = {}
    with open(f'{HERE}/dr4_known.csv') as fh:
        for r in csv.DictReader(fh):
            meta[int(r['source_id'])] = r
    with open(f'{HERE}/dr4_validation.pkl', 'rb') as fh:
        D = pickle.load(fh)
    res = D['results']
    L = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s); L.append(s)

    P("=" * 104)
    P(f"VALIDATION SUR DR4 REELLE -- {len(res)} orbites publiees retrouvees ?")
    P("=" * 104)
    P("")
    P("  Recherche AVEUGLE : la periode, l'excentricite et l'amplitude publiees")
    P("  ne sont pas donnees au fitter.  Tout vient du periodeogramme.")
    P("")
    rows = []
    for sid, r in res.items():
        m = meta.get(sid)
        if not m:
            continue
        try:
            Pp = float(m['period']); ep = float(m['eccentricity'])
            a0p = float(m['semi_major_axis'])
        except Exception:
            continue
        rows.append(dict(sid=sid, P=r['P'], Pp=Pp, e=r['e'], ep=ep,
                         a0=r['a0'], a0p=a0p, n=r['n'], dchi2=r['dchi2'],
                         sol=m['solution_type'], g=float(m['phot_g_mean_mag'])))
    if not rows:
        P("  aucun resultat"); return
    P(f"  {'source_id':>20}{'P_rec':>10}{'P_pub':>10}{'P/Pp':>8}"
      f"{'e_rec':>8}{'e_pub':>8}{'a0_rec':>9}{'a0_pub':>9}{'dchi2':>10}")
    for r in sorted(rows, key=lambda z: z['g'])[:25]:
        P(f"  {r['sid']:>20}{r['P']:>10.2f}{r['Pp']:>10.2f}"
          f"{r['P']/r['Pp']:>8.3f}{r['e']:>8.3f}{r['ep']:>8.3f}"
          f"{r['a0']:>9.3f}{r['a0p']:>9.3f}{r['dchi2']:>10.1f}")
    P("")
    rat = np.array([r['P'] / r['Pp'] for r in rows])
    ab = np.abs(rat - 1)
    for tol in (0.01, 0.02, 0.05, 0.10, 0.20, 0.50):
        k = int((ab < tol).sum())
        P(f"  periode a moins de {tol*100:>4.0f} %  : {k:>4}/{len(rows)}"
          f"  ({100*k/len(rows):5.1f} %)")
    P("")
    det = np.array([r['dchi2'] > 25 for r in rows])
    P(f"  dchi2 > 25 (seuil v1, pour memoire)  : {int(det.sum())}/{len(rows)}"
      f"  ({100*det.mean():.1f} %)")
    P(f"  periode mediane   P_rec/P_pub        : {np.median(rat):.4f}")
    P(f"  ecart-type log10 du ratio            : "
      f"{np.std(np.log10(rat)):.4f} dex")
    open(f'{HERE}/dr4_validation_report.txt', 'w').write("\n".join(L))


if __name__ == '__main__':
    if sys.argv[1] == 'scan':
        scan(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 6)
    else:
        report()
