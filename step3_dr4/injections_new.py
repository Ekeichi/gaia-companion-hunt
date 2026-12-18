#!/usr/bin/env python3
"""Injection / recovery campaign with the CORRECTED (frozen) search.

Mirrors campaign.py's injection grid but uses search2 (frequency-uniform period
grid + joint (e, M0) refinement).  Runs AFTER the null recalibration so both
use the identical statistic.

  phase 1 -> build and save the injected datasets (fast, jax, single process)
  phase 2 -> run the frozen search on each (parallel)
  phase 3 -> summarise recovery vs injected P, SNR proxy and eccentricity
"""
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

OUT = '/Users/antoine/gaia_hunt/mine/injections_new'

# --- the injection grid (same spirit as campaign.py) -------------------
NREP = 2
PS_YR = [83.9 / 365.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
SNRS = [5.0, 8.0, 12.0, 20.0, 40.0]
ES = [0.0, 0.3, 0.6, 0.9]
TPL_IDX = [0, 5, 11]              # faint / mid / bright real templates


def jobs(templates):
    js = []
    for ti in TPL_IDX:
        T = templates[ti]
        sigm = float(np.median(T['sigma']))
        ne = len(T['t_yr'])
        for P in PS_YR:
            for snr in SNRS:
                for e in ES:
                    for rep in range(NREP):
                        alpha = (snr * sigm * (1.0 + (P / 5.5) ** 2)
                                 / np.sqrt(ne))
                        js.append(dict(kind='inj', tpl=ti, P=P, snr=snr,
                                       e=e, rep=rep, alpha=alpha,
                                       seed=900000 + len(js)))
    return js


def phase1():
    import huntlib as H
    templates = H.load_templates()
    js = jobs(templates)
    print(f"phase 1: {len(js)} injections over {len(TPL_IDX)} templates",
          flush=True)
    store = {t: dict(y=[], sig=[], meta=[]) for t in TPL_IDX}
    t0 = time.time()
    for i, j in enumerate(js):
        T = templates[j['tpl']]
        al, ref, truth = H.inject(T, j['P'], j['e'], j['alpha'],
                                  seed=j['seed'],
                                  rng=np.random.default_rng(j['seed']))
        y, s = H.add_noise(al, T, seed=j['seed'] + 3)
        st = store[j['tpl']]
        st['y'].append(y)
        st['sig'].append(s)
        st['meta'].append(dict(P_inj=j['P'] * 365.25, e_inj=j['e'],
                               snr_inj=j['snr'], a0_inj=j['alpha'],
                               gmag=T['gmag'], seed=j['seed']))
        if st.get('t') is None:
            st['t'] = T['t_yr']
            st['psi'] = T['psi']
            st['pfac'] = T['pfac']
        if (i + 1) % 10000 == 0:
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
    from concurrent.futures import ProcessPoolExecutor
    with open(f'{OUT}_data.pkl', 'rb') as f:
        store = pickle.load(f)
    tasks, metas = [], []
    for t, st in sorted(store.items()):
        for k in range(len(st['y'])):
            tasks.append((len(tasks), st['y'][k], st['sig'][k],
                          st['t'], st['psi'], st['pfac']))
            metas.append(st['meta'][k])
    print(f"phase 2: {len(tasks)} injections on {njobs} workers", flush=True)
    d2 = np.zeros(len(tasks)); cP = np.zeros(len(tasks))
    cE = np.zeros(len(tasks)); cA = np.zeros(len(tasks))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=njobs) as ex:
        for n, (i, dd, P, e, a0) in enumerate(
                ex.map(_w, tasks, chunksize=4), 1):
            d2[i], cP[i], cE[i], cA[i] = dd, P, e, a0
            if n % 200 == 0:
                el = time.time() - t0
                print(f"  {n}/{len(tasks)} ({el:.0f}s, {n/el:.2f}/s)",
                      flush=True)
    np.savez_compressed(f'{OUT}_results.npz', dchi2=d2, P=cP, e=cE, a0=cA,
                        meta=np.array([json.dumps(m) for m in metas],
                                      dtype=object))
    print(f"phase 2 done {time.time()-t0:.0f}s", flush=True)


def phase3():
    z = np.load(f'{OUT}_results.npz', allow_pickle=True)
    meta = [json.loads(m) for m in z['meta']]
    d = z['dchi2']; P = z['P']
    rows = []
    for m, dd, pp in zip(meta, d, P):
        rec = (abs(pp - m['P_inj']) / m['P_inj'] < 0.10)
        rows.append((m['snr_inj'], m['P_inj'], m['e_inj'], dd,
                     rec, m['gmag']))
    print("=" * 90)
    print("RECOVERY (period within 10%) vs injected SNR and period")
    print("=" * 90)
    snrs = sorted(set(r[0] for r in rows))
    print(f"  {'SNR':>6}" + "".join(f"{p:>10.0f}" for p in PS_YR) + f"{'ALL':>9}")
    for s in snrs:
        line = f"  {s:>6.1f}"
        for p in PS_YR:
            sel = [r for r in rows if r[0] == s and abs(r[1] - p * 365.25) < 1
                   and r[3] > 25]
            rec = [r for r in sel if r[4]]
            line += f"{(100*len(rec)/len(sel) if sel else float('nan')):>9.0f}%"
        allsel = [r for r in rows if r[0] == s and r[3] > 25]
        allrec = [r for r in allsel if r[4]]
        line += f"{(100*len(allrec)/len(allsel) if allsel else float('nan')):>8.0f}%"
        print(line)
    print()
    print("  '%' = fraction with dchi2 > 25 (the OLD threshold, for reference")
    print("  only -- the new threshold is not frozen yet) AND period within 10%.")
    open('/Users/antoine/gaia_hunt/mine/injections_new_report.txt',
         'w').write("recovery table as printed above\n")


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else '1'
    if mode == '2':
        nj = 8
        if '--jobs' in sys.argv:
            nj = int(sys.argv[sys.argv.index('--jobs') + 1])
        phase2(nj)
    elif mode == '3':
        phase3()
    else:
        phase1()
