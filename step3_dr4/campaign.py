#!/usr/bin/env python3
"""Step 3 campaign: recovery rate and false-positive rate of the detection
statistic, on REAL Gaia DR4 prerelease epoch astrometry, injecting with
epochalypse's own reflex + noise model.

Two phases so that the jax injection stays in one process and the (pure numpy)
fitting can use all cores:

  phase 1  build every dataset (nulls + injections), save to .npz
  phase 2  run the detection statistic on each, save the results

Nothing here looks at real candidate data -- this step only characterises the
fitter.  The threshold is chosen from the null run at the end.
"""
from __future__ import annotations

import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import sys, json, time, argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H

HERE = '/Users/antoine/gaia_hunt/mine'
DATA = f'{HERE}/campaign'

# --- campaign design -------------------------------------------------------
TPL_IDS = [0, 5, 11]            # G = 7.15 (bright), 14.01 (mid), 20.46 (faint)
PS = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
SNRS = [3.0, 5.0, 8.0, 12.0, 20.0]
ES = [0.0, 0.3, 0.6, 0.9]
NREP = 3
N_NULL = 334                    # per template -> ~1000 nulls total
SEED0 = 20240524

# THE SEARCH GRID -- frozen with the threshold.  The detection statistic is a max
# over this grid, so the null distribution (and therefore the threshold) depends
# on it.  Any change here invalidates threshold.json.
GRID = dict(periods=np.exp(np.linspace(np.log(0.25), np.log(40.0), 150)),
            eccs=np.array([0.0, 0.2, 0.45, 0.7, 0.9]),
            m0s=np.arange(6) * 2.0 * np.pi / 6.0)


def job_list():
    jobs = []
    for t in TPL_IDS:
        for k in range(N_NULL):
            jobs.append(dict(kind='null', tpl=t, seed=SEED0 + 1_000_000 + t * 100_000 + k))
    for t in TPL_IDS:
        n = 0
        for P in PS:
            for snr in SNRS:
                for e in ES:
                    for r in range(NREP):
                        n += 1
                        jobs.append(dict(kind='inj', tpl=t, P=P, snr=snr, e=e, rep=r,
                                         seed=SEED0 + 2_000_000 + t * 100_000 + n))
    return jobs


def expected_dchi2(reflex, t, psi, pfac, sigma):
    """Noiseless delta-chi2 of the injected signal: after projecting out the 5
    astrometric columns.  This is the honest detectability axis, independent of
    the epochalypse SNR metric (which divides by (1+(P/T)^2))."""
    w = 1.0 / sigma**2
    D5 = H.astro_columns(t, psi, pfac)
    DtW = D5.T * w
    A = DtW @ D5
    b = DtW @ reflex
    p = np.linalg.solve(A, b)
    r = reflex - D5 @ p
    return float(np.sum(r * r * w))


def build_one(job, templates):
    """Return (y, sigma, meta, exp_dchi2) or None."""
    T = templates[job['tpl']]
    if job['kind'] == 'null':
        # astro-only signal + noise
        from epochalypse.astrometry import simulate_along_scan
        al, _ = simulate_along_scan(T['t_yr'], T['psi'], [], mstar=1.0, rstar=1.0,
                                    parallax=2.0, mu_alpha=20.0, mu_delta=-15.0,
                                    parallax_factor=T['pfac'], sigma_ueva=0.0,
                                    seed=int(job['seed']) % (2**31))
        al = np.asarray(al, dtype=float)
        meta = dict(kind='null', tpl=job['tpl'], seed=job['seed'], P=np.nan,
                    snr=np.nan, ecc=np.nan, alpha=np.nan, gmag=T['gmag'])
        exp = 0.0
    else:
        alpha = H.alpha_for_snr(job['P'], job['snr'], np.median(T['sigma']),
                                len(T['t_yr']))
        al, ref, tr = H.inject(T, job['P'], job['e'], alpha, seed=job['seed'],
                               rng=np.random.default_rng(job['seed']))
        meta = dict(kind='inj', tpl=job['tpl'], seed=job['seed'], P=job['P'],
                    snr=job['snr'], ecc=job['e'], alpha=float(tr['alpha_mas']),
                    gmag=T['gmag'], inc=tr['inc'], Omega=tr['Omega'],
                    omega=tr['omega'], M0=tr['M0'],
                    m_companion_msun=tr['m_companion_msun'])
        exp = expected_dchi2(ref, T['t_yr'], T['psi'], T['pfac'], T['sigma'])
    y, s_eff = H.add_noise(al, T, seed=job['seed'] + 7)
    return y, s_eff, meta, T['t_yr'], T['psi'], T['pfac'], exp


def phase1(args):
    templates = H.load_templates()
    jobs = job_list()
    print(f"phase 1: building {len(jobs)} datasets "
          f"({sum(1 for j in jobs if j['kind']=='null')} nulls, "
          f"{sum(1 for j in jobs if j['kind']=='inj')} injections)", flush=True)
    ys, sigs, metas, exps = [], [], [], []
    t0 = time.time()
    for i, job in enumerate(jobs):
        y, s_eff, meta, t_yr, psi, pfac, exp = build_one(job, templates)
        ys.append(y); sigs.append(s_eff); metas.append(meta); exps.append(exp)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(jobs)}  ({time.time()-t0:.0f}s)", flush=True)
    np.savez_compressed(f'{DATA}_data.npz',
                        y=np.array(ys, dtype=object), sig=np.array(sigs, dtype=object),
                        meta=np.array([json.dumps(m) for m in metas], dtype=object),
                        exp=np.array(exps, dtype=float),
                        tpl_ids=np.array(TPL_IDS))
    json.dump(dict(templates=[dict(source_id=t['source_id'], gmag=t['gmag'],
                                  n_epochs=t['n_epochs'], sigma_med=float(np.median(t['sigma'])))
                              for t in templates]),
              open(f'{DATA}_templates.json', 'w'), indent=1)
    print(f"phase 1 done in {time.time()-t0:.0f}s", flush=True)


def _worker(payload):
    i, y, sig, meta_json, t_yr, psi, pfac, periods, eccs, m0s = payload
    d, cell, c0 = H.detect_statistic(t_yr, psi, pfac, y, sig,
                                     periods=periods, eccs=eccs, m0s=m0s)
    return i, d, cell, c0


def phase2(args):
    z = np.load(f'{DATA}_data.npz', allow_pickle=True)
    metas = [json.loads(s) for s in z['meta']]
    templates = H.load_templates()
    tasks = []
    periods, eccs, m0s = GRID['periods'], GRID['eccs'], GRID['m0s']
    for i, m in enumerate(metas):
        T = templates[m['tpl']]
        tasks.append((i, z['y'][i], z['sig'][i], '', T['t_yr'], T['psi'],
                      T['pfac'], periods, eccs, m0s))
    print(f"phase 2: {len(tasks)} detection statistics on "
          f"{args.jobs} workers", flush=True)
    t0 = time.time()
    out = [None] * len(tasks)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for k, res in enumerate(ex.map(_worker, tasks, chunksize=4)):
            out[res[0]] = res
            if (k + 1) % 100 == 0:
                print(f"  {k+1}/{len(tasks)}  ({time.time()-t0:.0f}s)", flush=True)
    dchi2 = np.array([o[1] for o in out])
    cellP = np.array([o[2]['period'] for o in out])
    cellE = np.array([o[2]['ecc'] for o in out])
    cellA = np.array([o[2]['alpha_amp'] for o in out])
    chi0 = np.array([o[3] for o in out])
    np.savez_compressed(f'{DATA}_results.npz', dchi2=dchi2, cellP=cellP,
                        cellE=cellE, cellA=cellA, chi2_null=chi0,
                        meta=np.array([json.dumps(m) for m in metas], dtype=object))
    print(f"phase 2 done in {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['1', '2'])
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    if a.phase == '1':
        phase1(a)
    else:
        phase2(a)
