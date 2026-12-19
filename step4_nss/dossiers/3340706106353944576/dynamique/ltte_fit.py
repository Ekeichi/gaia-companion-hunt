"""O-C of the 1.1857-d EB vs light-travel-time effect (LTTE) of the Gaia 857-d orbit, plus alternatives.
Reads eclipse_times.csv (timing.py). Writes ltte_results.json and ltte_posterior.npy (joint RV+timing MCMC)."""
import json, sys
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from common import G, DATA, ltte_eb, rv1, C_KMS

BASE = {'S6': 'QLP_KSP', 'S71': 'SPOC_PDC', 'S72': 'SPOC_PDC', 'S98': 'OWN', 'S1751': 'SPOC_PDC'}
P0, T00 = 1.1857112, 3260.9264
FM_FIX = dict(P=G['P'], Tp=G['Tp'], e=G['e'], w=G['w'], K1=G['K1'])


def select(pipes=BASE, t_occ=3997.0):
    d = pd.read_csv('eclipse_times.csv')
    d = d[[BASE.get(s) is not None and pipes.get(s) == p for s, p in zip(d.sector, d.pipeline)]].copy()
    med = d.groupby('kind').depth.transform('median')
    keep = (d.depth / med).between(0.6, 1.5) & (d.err < 3 / 1440) & ~((d.sector == 'S98') & (d.tmin < t_occ))
    d = d[keep].copy()
    d['ph'] = np.where(d.kind == 'sec', 0.5, 0.0)
    return d.reset_index(drop=True)


def model(p, d, kind='ltte', orb=FM_FIX):
    """p = [T0, P, dsec, extra...]; times in days."""
    t_lin = p[0] + p[1] * (d.n.values + d.ph.values) + p[2] * (d.kind.values == 'sec')
    x = (d.n.values + d.ph.values) * p[1]
    if kind == 'lin':
        return t_lin
    if kind == 'quad':
        return t_lin + p[3] * x**2
    if kind == 'cubic':
        return t_lin + p[3] * x**2 + p[4] * x**3
    if kind == 'ltte':
        return t_lin + ltte_eb(d.tmin.values, p[3], **orb)
    raise ValueError(kind)


def fit(d, kind, err, orb=FM_FIX, p0=None):
    npar = {'lin': 3, 'quad': 4, 'cubic': 5, 'ltte': 4}[kind]
    p0 = p0 if p0 is not None else [T00, P0, 0.0, 0.88 if kind == 'ltte' else 0.0, 0.0][:npar]
    r = least_squares(lambda p: (d.tmin.values - model(p, d, kind, orb)) / err, p0, x_scale=[1e-3, 1e-7, 1e-3, 0.1, 1e-12][:npar])
    J = r.jac; cov = np.linalg.pinv(J.T @ J)   # pinv: dsec is unconstrained when only one eclipse type is fitted
    return r.x, np.sqrt(np.diag(cov)), 2 * r.cost, len(d) - npar


def bic(chi2, k, n):
    return chi2 + k * np.log(n)


def noise_scale(d, kind='ltte'):
    """Per-sector error inflation so that the best LTTE model has chi2/dof = 1 in each sector (red noise of the giant)."""
    err = d.err.values.copy()
    for _ in range(3):
        p, _, _, _ = fit(d, kind, err)
        res = (d.tmin.values - model(p, d, kind)) / err
        for s in d.sector.unique():
            m = (d.sector == s).values
            err[m] *= max(1.0, np.sqrt(np.mean(res[m]**2)))
    return err


def report(d, err, tag):
    out = {}
    n = len(d)
    for kind in ('lin', 'quad', 'cubic', 'ltte'):
        p, e, chi2, dof = fit(d, kind, err)
        out[kind] = dict(chi2=round(chi2, 1), dof=dof, bic=round(bic(chi2, len(p), n), 1), p=p.tolist(), e=e.tolist())
    A, sA = out['ltte']['p'][3], out['ltte']['e'][3]
    out['A'] = (A, sA)
    print(f'[{tag}] N={n}  chi2/dof: lin {out["lin"]["chi2"]}/{out["lin"]["dof"]}  quad {out["quad"]["chi2"]}  cubic {out["cubic"]["chi2"]}'
          f'  LTTE(Gaia fixed) {out["ltte"]["chi2"]}/{out["ltte"]["dof"]}  ->  A = M1/M2 = {A:.3f} +- {sA:.3f}'
          f'  dBIC(quad-ltte) = {out["quad"]["bic"] - out["ltte"]["bic"]:.1f}  dBIC(cubic-ltte) = {out["cubic"]["bic"] - out["ltte"]["bic"]:.1f}')
    return out


def masses(A, sinI=np.sin(np.radians(G['i'])), K1=G['K1'], P=G['P'], e=G['e']):
    fm = 1.0361e-7 * (1 - e**2)**1.5 * K1**3 * P   # Msun
    M2 = fm * (1 + A)**2 / sinI**3
    return fm, A * M2, M2


# ---------- joint fit: 23 Gaia epoch RVs + eclipse times, outer orbit free (no Gaia-solution priors) ----------
def joint_resid(q, d, err, t_rv, v_rv, e_rv):
    T0, P, dsec, A, Pout, Tp, sqe_c, sqe_s, K1, gam = q
    e = sqe_c**2 + sqe_s**2
    if not (0 <= e < 0.9) or K1 <= 0:
        return np.full(len(d) + len(t_rv), 1e3)
    w = np.degrees(np.arctan2(sqe_s, sqe_c)) % 360
    orb = dict(P=Pout, Tp=Tp, e=e, w=w, K1=K1)
    r1 = (d.tmin.values - model([T0, P, dsec, A], d, 'ltte', orb)) / err
    r2 = (v_rv - rv1(t_rv, P=Pout, Tp=Tp, e=e, w=w, K1=K1, gamma=gam)) / e_rv
    return np.r_[r1, r2]


def joint(d, err, nwalk=40, nstep=6000, seed=0):
    import emcee
    r = pd.read_parquet(f'{DATA}/ep_rv.parquet')
    t_rv = r.obs_time_rv.values + 2455197.5 - 2457000
    v_rv, e_rv = r.radial_velocity.values, r.radial_velocity_error.values
    se, we = np.sqrt(G['e']), np.radians(G['w'])
    q0 = np.array([T00, P0, 0.0, 0.88, G['P'], G['Tp'], se * np.cos(we), se * np.sin(we), G['K1'], G['gamma']])
    ls = least_squares(joint_resid, q0, args=(d, err, t_rv, v_rv, e_rv),
                       x_scale=[1e-3, 1e-7, 1e-3, .1, 1, 1, .01, .01, .1, .1])
    chi_rv = np.sum(joint_resid(ls.x, d, err, t_rv, v_rv, e_rv)[len(d):]**2)
    e_rv_s = e_rv * max(1, np.sqrt(chi_rv / (len(t_rv) - 6)))   # Gaia RV errors look overestimated; never shrink them
    lnp = lambda q: -0.5 * np.sum(joint_resid(q, d, err, t_rv, v_rv, e_rv_s)**2)
    J = ls.jac; cov = np.linalg.pinv(J.T @ J)
    rng = np.random.default_rng(seed)
    p0 = rng.multivariate_normal(ls.x, cov, nwalk)
    s = emcee.EnsembleSampler(nwalk, len(q0), lnp)
    s.run_mcmc(p0, nstep, progress=False)
    ch = s.get_chain(discard=nstep // 3, thin=10, flat=True)
    return ls.x, ch, chi_rv, len(t_rv)


if __name__ == '__main__':
    d = select()
    err0 = d.err.values
    print('eclipses per sector:', d.groupby(['sector', 'kind']).size().to_dict())
    err = noise_scale(d)
    print('error inflation per sector:', {s: round(float(np.median(err[(d.sector == s).values] / err0[(d.sector == s).values])), 2) for s in d.sector.unique()})
    res = {'baseline': report(d, err, 'baseline SPOC/QLP/own, per-sector inflated errors')}
    res['formal_errors'] = report(d, err0, 'same, formal errors only')
    # O-C table (binned per TESS orbit ~13 d) for the record
    p = res['baseline']['lin']['p']
    pl = res['baseline']['ltte']['p']
    d['oc_lin_ltte'] = (d.tmin - model(pl[:3] + [0.0], d, 'ltte')) * 1440
    d['ltte_fit'] = ltte_eb(d.tmin.values, pl[3]) * 1440
    d['orb'] = np.floor((d.tmin - 1468) / 13.0).astype(int)
    w = 1 / err**2
    tab = d.assign(w=w, wx=w * d.oc_lin_ltte).groupby('orb').agg(t=('tmin', 'mean'), N=('n', 'size'), sw=('w', 'sum'), swx=('wx', 'sum'), ltte=('ltte_fit', 'mean'))
    tab['oc'] = tab.swx / tab.sw; tab['err'] = 1440 / np.sqrt(tab.sw)
    print(tab[['t', 'N', 'oc', 'err', 'ltte']].round(2).to_string())
    res['oc_table_min'] = tab[['t', 'N', 'oc', 'err', 'ltte']].round(3).to_dict('list')

    # alternative pipelines
    for tag, pipes in {'QLP only': {'S6': 'QLP_KSP', 'S71': 'QLP_DET', 'S72': 'QLP_DET', 'S98': 'QLP_DET', 'S1751': 'SPOC_PDC'},
                       'own TESScut only (+SPOC S1751)': {'S6': 'OWN', 'S71': 'OWN', 'S72': 'OWN', 'S98': 'OWN', 'S1751': 'SPOC_PDC'},
                       'QLP SAP S6/S98': {'S6': 'QLP_SAP', 'S71': 'SPOC_PDC', 'S72': 'SPOC_PDC', 'S98': 'QLP_SAP', 'S1751': 'SPOC_PDC'}}.items():
        dd = select(pipes); res[tag] = report(dd, noise_scale(dd), tag)
    # primaries vs secondaries (spots, apsidal motion)
    for k in ('pri', 'sec'):
        dd = d[d.kind == k].reset_index(drop=True)
        ee = err[(d.kind == k).values]
        p_, e_, c_, f_ = fit(dd, 'ltte', ee, p0=[T00, P0, 0.0, 0.88])
        res[f'only_{k}'] = dict(A=p_[3], sA=e_[3], chi2=c_, dof=f_)
        print(f'[only {k}] A = {p_[3]:.3f} +- {e_[3]:.3f}  chi2 {c_:.1f}/{f_}')
    # pri-sec difference per sector: apsidal motion or spot-induced anticorrelation would show up here
    diffs = []
    for s in d.sector.unique():
        m = (d.sector == s).values
        r_ = (d.tmin - model(pl, d, 'ltte')).values * 1440
        a, b = r_[m & (d.kind == 'pri').values], r_[m & (d.kind == 'sec').values]
        ea, eb = err[m & (d.kind == 'pri').values] * 1440, err[m & (d.kind == 'sec').values] * 1440
        if len(a) and len(b):
            ma, mb = np.average(a, weights=ea**-2), np.average(b, weights=eb**-2)
            diffs.append((s, round(ma - mb, 2), round(float(np.sqrt(1 / np.sum(ea**-2) + 1 / np.sum(eb**-2))), 2)))
    res['pri_minus_sec_resid_min'] = diffs
    print('pri - sec residual per sector (min):', diffs)
    print('secondary offset from phase 0.5 (min):', round(pl[2] * 1440, 2), '+-', round(res['baseline']['ltte']['e'][2] * 1440, 2),
          '-> e cos w_in ~', round(np.pi / 4 * pl[2] / P0 * 2, 5))
    # sign test: physical LTTE of the companion needs A > 0
    # occultation window included (eclipses before 3997 kept if depth passes)
    dd = select(t_occ=0); res['incl_S98_start'] = report(dd, noise_scale(dd), 'S98 start included')
    # outer orbit free within Gaia errors (Gaussian priors on P, Tp, e, w, K1; independent) - MCMC
    import emcee
    def lnp_prior(q):
        T0, P, dsec, A, Pout, Tp, e, w, K1 = q
        if not (0 < e < 0.9 and -2 < A < 5):
            return -np.inf
        orb = dict(P=Pout, Tp=Tp, e=e, w=w, K1=K1)
        r1 = (d.tmin.values - model([T0, P, dsec, A], d, 'ltte', orb)) / err
        pri = ((Pout - G['P']) / G['sP'])**2 + ((Tp - G['Tp']) / G['sTp'])**2 + ((e - G['e']) / G['se'])**2 + ((w - G['w']) / G['sw'])**2 + ((K1 - G['K1']) / G['sK1'])**2
        return -0.5 * (np.sum(r1**2) + pri)
    q0 = np.r_[pl, G['P'], G['Tp'], G['e'], G['w'], G['K1']]
    sc = np.array([1e-4, 1e-8, 1e-4, 0.03, G['sP'], G['sTp'], G['se'], G['sw'], G['sK1']])
    rng = np.random.default_rng(2)
    smp = emcee.EnsembleSampler(36, 9, lnp_prior)
    smp.run_mcmc(q0 + sc * rng.normal(size=(36, 9)), 5000, progress=False)
    ch = smp.get_chain(discard=1500, thin=10, flat=True)
    qs = np.percentile(ch, [16, 50, 84], axis=0)
    names = ['T0', 'P_EB', 'dsec', 'A', 'P_out', 'T_peri', 'e', 'w', 'K1']
    res['gaia_prior_mcmc'] = {n: [float(qs[1, i]), float(qs[1, i] - qs[0, i]), float(qs[2, i] - qs[1, i])] for i, n in enumerate(names)}
    print('[Gaia-prior MCMC] ' + '  '.join(f'{n}={qs[1,i]:.6g} (-{qs[1,i]-qs[0,i]:.2g}/+{qs[2,i]-qs[1,i]:.2g})' for i, n in enumerate(names) if n not in ('T0',)))
    # joint RV + timing, outer orbit free
    best, chain, chi_rv, nrv = joint(d, err)
    np.save('ltte_posterior.npy', chain)
    jn = ['T0', 'P_EB', 'dsec', 'A', 'P_out', 'T_peri', 'sqe_c', 'sqe_s', 'K1', 'gamma']
    ee = chain[:, 6]**2 + chain[:, 7]**2; ww = np.degrees(np.arctan2(chain[:, 7], chain[:, 6])) % 360
    pct = lambda x: [float(np.median(x)), float(np.median(x) - np.percentile(x, 16)), float(np.percentile(x, 84) - np.median(x))]
    res['joint_rv_timing'] = {n: pct(chain[:, i]) for i, n in enumerate(jn)}
    res['joint_rv_timing'].update(e=pct(ee), w=pct(ww), chi2_rv_best=float(chi_rv), n_rv=nrv)
    fm, M1, M2 = masses(chain[:, 3], K1=chain[:, 8], P=chain[:, 4], e=ee)
    res['joint_rv_timing'].update(M1=pct(M1), M2=pct(M2), fM=pct(fm), M1_over_M2_gt0_frac=float(np.mean(chain[:, 3] > 0)))
    print('[joint RV+timing] ' + '  '.join(f'{k}={v[0]:.6g} (-{v[1]:.2g}/+{v[2]:.2g})' for k, v in res['joint_rv_timing'].items() if isinstance(v, list) and k not in ('T0', 'sqe_c', 'sqe_s')))
    json.dump(res, open('ltte_results.json', 'w'), indent=1, default=float)
