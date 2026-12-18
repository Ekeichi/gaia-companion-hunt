#!/usr/bin/env python3
"""Recalibration of the detection statistic with the CORRECTED search.

Claude #6: "Then redo nulls and injections with the final search. The threshold
depends on the search, so recalibrate after every search change."

The previous 10,008-null run is VOID: it used the old search (log-uniform
period grid, no eccentricity refinement), so its statistic is not the statistic
this search produces.

Usage:  nulls_new.py 1            # generate + save the null datasets
        nulls_new.py 2 --jobs 8   # run the corrected search in parallel
        nulls_new.py time         # time a single statistic and exit
"""
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

OUT = '/Users/antoine/gaia_hunt/mine/nulls_new'
N_TOTAL = 10000
S_TAG = 'search2_v1'          # the FROZEN search configuration


def jobs(n_templates=12, n_total=N_TOTAL, seed0=77000):
    tpl = list(range(n_templates))
    js = []
    for i in range(n_total):
        js.append(dict(kind='null', tpl=tpl[i % n_templates],
                       seed=seed0 + i))
    return js


def build_one(job, templates):
    """No-companion dataset on REAL epochs. Identical recipe to the old run."""
    import huntlib as H
    T = templates[job['tpl']]
    al, _ = H.simulate_along_scan(
        T['t_yr'], T['psi'], [], mstar=1.0, rstar=1.0, parallax=2.0,
        mu_alpha=20.0, mu_delta=-15.0, parallax_factor=T['pfac'],
        sigma_ueva=0.0, seed=int(job['seed']) % (2 ** 31))
    al = np.asarray(al, dtype=float)
    y, s_eff = H.add_noise(al, T, seed=job['seed'] + 7)
    return y, s_eff, T


def phase1():
    import huntlib as H
    templates = H.load_templates()
    js = jobs(n_templates=len(templates))
    print(f"phase 1: {len(js)} nulls over {len(templates)} templates",
          flush=True)
    store = {t: dict(y=[], sig=[]) for t in range(len(templates))}
    t0 = time.time()
    for i, j in enumerate(js):
        y, s, T = build_one(j, templates)
        st = store[j['tpl']]
        st['y'].append(y)
        st['sig'].append(s)
        if st.get('t') is None:
            st['t'] = T['t_yr']
            st['psi'] = T['psi']
            st['pfac'] = T['pfac']
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{len(js)} ({time.time()-t0:.0f}s)", flush=True)
    for t, st in store.items():
        st['y'] = np.asarray(st['y'], dtype=float)
        st['sig'] = np.asarray(st['sig'], dtype=float)
    with open(f'{OUT}_data.pkl', 'wb') as f:
        pickle.dump(store, f, protocol=4)
    print(f"phase 1 done {time.time()-t0:.0f}s", flush=True)


def _w(a):
    import search2 as S
    i, y, s, t, psi, pfac = a
    r = S.search(t, psi, pfac, y, s)
    return i, r['dchi2'], r['P'] * 365.25, r['e'], r['a0']


def phase2(njobs):
    import search2 as S
    from concurrent.futures import ProcessPoolExecutor
    with open(f'{OUT}_data.pkl', 'rb') as f:
        store = pickle.load(f)
    tasks = []
    for t, st in sorted(store.items()):
        for k in range(len(st['y'])):
            tasks.append((len(tasks), st['y'][k], st['sig'][k],
                          st['t'], st['psi'], st['pfac']))
    print(f"phase 2: {len(tasks)} nulls on {njobs} workers "
          f"(frozen search = {S_TAG})", flush=True)
    d2 = np.zeros(len(tasks)); cPs = np.zeros(len(tasks))
    cEs = np.zeros(len(tasks)); cAs = np.zeros(len(tasks))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=njobs) as ex:
        for n, (i, dd, P, e, a0) in enumerate(
                ex.map(_w, tasks, chunksize=4), 1):
            d2[i], cPs[i], cEs[i], cAs[i] = dd, P, e, a0
            if n % 200 == 0:
                el = time.time() - t0
                print(f"  {n}/{len(tasks)} ({el:.0f}s, {n/el:.2f}/s)",
                      flush=True)
    np.savez_compressed(f'{OUT}_results.npz', dchi2=d2, P=cPs, e=cEs, a0=cAs)
    print(f"phase 2 done {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else '1'
    if mode == 'time':
        import search2 as S
        import huntlib as H
        templates = H.load_templates()
        js = jobs(n_templates=len(templates))
        y, s, T = build_one(js[0], templates)
        t0 = time.time()
        r = S.search(T['t_yr'], T['psi'], T['pfac'], y, s)
        dt = time.time() - t0
        print(f"one corrected statistic: {dt:.2f} s "
              f"(dchi2={r['dchi2']:.2f}, P={r['P']*365.25:.1f} d)")
        print(f"-> 10000 nulls on 8 workers ~ {10000*dt/8/3600:.2f} h")
    elif mode == '2':
        nj = 8
        if '--jobs' in sys.argv:
            nj = int(sys.argv[sys.argv.index('--jobs') + 1])
        phase2(nj)
    else:
        phase1()
