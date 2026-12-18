#!/usr/bin/env python3
"""VALIDATION v2 on real DR4, with the single-star projection applied.

Same test as validate_dr4.py but using dr4lib (gaiasupdate 6p fit +
(I-H) projection).  Runs the blind search on every cached DR4 epoch file that
has a published NSS orbit and compares P, e and a0.

Usage:
  validate_dr4b.py scan <n> <workers>
  validate_dr4b.py report
"""
import csv
import glob
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
sys.path.insert(0, '/tmp/ExoPlanetLab')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

CACHE = '/Users/antoine/gaia_hunt/dr4_epochs'
HERE = '/Users/antoine/gaia_hunt/mine'


def _work(a):
    import dr4lib as D
    sid = a
    try:
        F = D.load(sid)
        if F.dof0 < 100:
            return sid, None, f'only {F.dof0} epochs'
        r = F.search()
        return sid, dict(P=r['P'] * 365.25, e=r['e'], a0=r['a0'],
                         dchi2=r['dchi2'], chi2=r['chi2'],
                         chinull=r['chi2_null'], n=r['n']), None
    except Exception as exc:
        return sid, None, f'{type(exc).__name__}: {exc}'


def scan(nmax, nworkers):
    from concurrent.futures import ProcessPoolExecutor
    meta = {}
    with open(f'{HERE}/dr4_known.csv') as fh:
        for r in csv.DictReader(fh):
            meta[int(r['source_id'])] = r
    ids = []
    for p in sorted(glob.glob(f'{CACHE}/EPOCH_*.xml')):
        sid = int(os.path.basename(p)[6:-4])
        if sid in meta:
            ids.append(sid)
    ids = ids[:nmax]
    print(f'{len(ids)} sources with a cached epoch file AND a published orbit',
          flush=True)
    out, errs = {}, {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=nworkers) as ex:
        for i, (sid, res, err) in enumerate(ex.map(_work, ids, chunksize=1), 1):
            if res:
                out[sid] = res
            else:
                errs[sid] = err
            if i % 20 == 0 or i == len(ids):
                el = time.time() - t0
                print(f'  {i}/{len(ids)}  {el:.0f}s  '
                      f'({i/max(el,1e-9):.2f}/s, reste ~'
                      f'{(len(ids)-i)/max(i/max(el,1e-9),1e-9)/60:.0f} min)',
                      flush=True)
    with open(f'{HERE}/dr4_validation_b.pkl', 'wb') as fh:
        pickle.dump(dict(results=out, errors=errs), fh)
    print(f'done: {len(out)} ok, {len(errs)} failed, {time.time()-t0:.0f}s')
    for s, e in list(errs.items())[:5]:
        print('   ERR', s, e)


def report():
    meta = {}
    with open(f'{HERE}/dr4_known.csv') as fh:
        for r in csv.DictReader(fh):
            meta[int(r['source_id'])] = r
    with open(f'{HERE}/dr4_validation_b.pkl', 'rb') as fh:
        Dd = pickle.load(fh)
    res, L = Dd['results'], []

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        L.append(s)

    P('=' * 108)
    P(f'VALIDATION v2 (projection (I-H) appliquee) -- {len(res)} orbites publiees')
    P('=' * 108)
    rows = []
    for sid, r in res.items():
        m = meta.get(sid)
        if not m:
            continue
        try:
            rows.append(dict(sid=sid, P=r['P'], Pp=float(m['period']),
                             e=r['e'], ep=float(m['eccentricity']),
                             a0=r['a0'], a0p=float(m['semi_major_axis']),
                             dchi2=r['dchi2'], g=float(m['phot_g_mean_mag']),
                             chi2=r['chi2'] / max(r['n'] - 4, 1)))
        except Exception:
            continue
    if not rows:
        P('  aucun resultat')
        return
    P('')
    P(f"  {'source_id':>20}{'P_rec':>10}{'P_pub':>10}{'P/Pp':>8}{'e_rec':>8}"
      f"{'e_pub':>8}{'a0_rec':>9}{'a0_pub':>9}{'chi2/dof':>10}")
    for r in sorted(rows, key=lambda z: z['g'])[:30]:
        P(f"  {r['sid']:>20}{r['P']:>10.2f}{r['Pp']:>10.2f}{r['P']/r['Pp']:>8.3f}"
          f"{r['e']:>8.3f}{r['ep']:>8.3f}{r['a0']:>9.3f}{r['a0p']:>9.3f}"
          f"{r['chi2']:>10.2f}")
    rat = np.array([r['P'] / r['Pp'] for r in rows])
    ab = np.abs(rat - 1)
    P('')
    for tol in (0.01, 0.02, 0.05, 0.10, 0.20, 0.50):
        k = int((ab < tol).sum())
        P(f'  periode a moins de {tol*100:>4.0f} %  : {k:>4}/{len(rows)}'
          f'  ({100*k/len(rows):5.1f} %)')
    P('')
    P(f"  ratio median P_rec/P_pub : {np.median(rat):.4f}")
    P(f"  dispersion log10 du ratio : {np.std(np.log10(rat)):.4f} dex")
    P(f"  chi2/dof median du fit    : {np.median([r['chi2'] for r in rows]):.3f}")
    P('')
    P('  RESULTAT : ' + ('SUCCES' if (ab < 0.02).mean() > 0.5
                         else 'ECHEC' if (ab < 0.02).mean() < 0.2
                         else 'PARTIEL'))
    open(f'{HERE}/dr4_validation_b_report.txt', 'w').write("\n".join(L))


if __name__ == '__main__':
    if sys.argv[1] == 'scan':
        scan(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 6)
    else:
        report()
