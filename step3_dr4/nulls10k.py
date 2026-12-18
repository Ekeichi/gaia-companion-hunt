#!/usr/bin/env python3
"""10,000-null calibration of the frozen detection statistic.

Same grid, same noise recipe, same sigma-normalisation as campaign.py -- only the
number of nulls changes.  All 12 real prerelease epoch templates are used so the
null is representative of the real epoch geometry (N from 462 to 824).

Phase 1 builds the datasets (needs jax, single process).
Phase 2 runs the detection statistic on all cores (pure numpy).
"""
from __future__ import annotations

import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import sys, json, time, argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H
import campaign as C

HERE = '/Users/antoine/gaia_hunt/mine'
OUT = f'{HERE}/nulls10k'
N_PER_TEMPLATE = 834          # 12 * 834 = 10,008
N_TEMPLATES = 12
SEED0 = 777000000


def jobs():
    out = []
    for t in range(N_TEMPLATES):
        for k in range(N_PER_TEMPLATE):
            out.append(dict(kind='null', tpl=t, seed=SEED0 + t * 100000 + k))
    return out


def phase1():
    """Store one (n_null_per_template, N_t) float array per template.

    Deliberately NOT an object array: np.load of a pickled object npz hung for
    minutes at 100% CPU.  Plain 2-D float blocks + pickle are instant.
    """
    import pickle
    templates = H.load_templates()
    js = jobs()
    print(f"phase 1: {len(js)} nulls over {len(templates)} templates", flush=True)
    t0 = time.time()
    store = {t: dict(y=[], sig=[], t=None, psi=None, pfac=None, meta=[])
             for t in range(len(templates))}
    for i, j in enumerate(js):
        y, s, m, t_yr, psi, pfac, _exp = C.build_one(j, templates)
        st = store[j['tpl']]
        st['y'].append(y); st['sig'].append(s); st['meta'].append(m)
        if st['t'] is None:
            st['t'], st['psi'], st['pfac'] = t_yr, psi, pfac
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{len(js)} ({time.time()-t0:.0f}s)", flush=True)
    for t, st in store.items():
        st['y'] = np.asarray(st['y'], dtype=float)
        st['sig'] = np.asarray(st['sig'], dtype=float)
    with open(f'{OUT}_data.pkl', 'wb') as f:
        pickle.dump(store, f, protocol=4)
    n = sum(len(st['y']) for st in store.values())
    print(f"phase 1 done {time.time()-t0:.0f}s  ({n} nulls)", flush=True)


def _w(p):
    i, y, sig, t, psi, pfac = p
    d, cell, c0 = H.detect_statistic(t, psi, pfac, y, sig, **C.GRID)
    return i, d, cell, c0


def phase2(njobs):
    import pickle
    with open(f'{OUT}_data.pkl', 'rb') as f:
        store = pickle.load(f)
    tasks, metas = [], []
    for t, st in sorted(store.items()):
        for k in range(len(st['y'])):
            tasks.append((len(tasks), st['y'][k], st['sig'][k],
                          st['t'], st['psi'], st['pfac']))
            metas.append(st['meta'][k])
    print(f"phase 2: {len(tasks)} on {njobs} workers", flush=True)
    t0 = time.time()
    d2 = np.zeros(len(tasks)); cP = np.zeros(len(tasks)); cE = np.zeros(len(tasks))
    cA = np.zeros(len(tasks))
    k = 0
    with ProcessPoolExecutor(max_workers=njobs) as ex:
        for i, d, cell, c0 in ex.map(_w, tasks, chunksize=8):
            d2[i] = d; cP[i] = cell['period']; cE[i] = cell['ecc']
            cA[i] = cell['alpha_amp']
            k += 1
            if k % 500 == 0:
                print(f"  {k}/{len(tasks)} ({time.time()-t0:.0f}s, "
                      f"{k/(time.time()-t0):.1f}/s)", flush=True)
    np.savez_compressed(f'{OUT}_results.npz', dchi2=d2, cellP=cP, cellE=cE,
                        cellA=cA,
                        meta=np.array([json.dumps(m) for m in metas], dtype=object))
    dt = time.time() - t0
    print(f"phase 2 done {dt:.0f}s  -> {dt/len(tasks)*njobs:.2f} s per statistic "
          f"single-core", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['1', '2'])
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    phase1() if a.phase == '1' else phase2(a.jobs)
