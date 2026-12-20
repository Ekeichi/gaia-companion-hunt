#!/usr/bin/env python3
"""Every number, table and machine-readable file of the paper, from the pipeline outputs.
Run after `triples.py select`, `run` and `catalog`; then figs.py; then compile paper.tex.
Writes numbers.json, numbers.tex (one LaTeX macro per quoted number), table_*.tex and the public CSV files."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import triples as T  # noqa: E402

SPEC = ['AstroSpectroSB1', 'SB1']
RNG = np.random.default_rng(20261220)
q = lambda s, p=(10, 50, 90): [round(float(np.nanpercentile(s, x)), 3) for x in p]  # noqa: E731


def load():
    c = pd.read_csv(T.OUT / 'candidates.csv')
    res = {}
    for line in open(T.OUT / 'ltte.jsonl'):
        r = json.loads(line)
        res[r['source_id']] = r
    return c, res, pd.read_csv(HERE.parent / 'triples_results' / 'catalog.csv')


def tested(c):
    """The candidates handed to TESS: the same cut as triples.run()."""
    spec = c.solution_type.isin(SPEC)
    return c[c.solution_type.isin(T.OUTER) & np.where(spec, c.ltte_min.between(0.5, 120), c.ltte_min.between(2, 60))]


def passes(f, r):
    """Detection criteria and amplitude plausibility of one fit (orbit-dependent parts of the grading)."""
    if not (abs(f['A']) / f['sA'] > 5 and f['chi2_quad'] - f['chi2_ltte'] > 25 and f['chi2_ltte'] / max(f['dof'], 1) < 5):
        return False
    if r.solution_type in SPEC:
        fM = 1.0361e-7 * (1 - r.eccentricity ** 2) ** 1.5 * r.semi_amplitude_primary ** 3 * r.period
        return abs(f['A']) * fM * (1 + abs(f['A'])) ** 2 < 6
    return 0.3 <= abs(f['A']) <= 3


def derange(ids):
    """A random permutation with no fixed point."""
    ids = list(ids)
    p = RNG.permutation(len(ids))
    return [ids[i] for i in np.roll(p, 1)[np.argsort(p)]]


# ---------------------------------------------------------------------------------------------------------- tests
def null_tests(series, cc, n, ab_ids):
    """False alarms: every timing series refitted with a wrong orbit, six phase shifts (0.2-0.8 of the period) and five
    exchanges with another system of the same kind (no system keeps its own). Same detection, grading and jackknife."""
    trials, rows_all = {}, []
    orbits = [('shift', f, cc) for f in (0.2, 0.25, 0.3, 0.7, 0.75, 0.8)]
    for k in range(5):
        sw = cc.copy()
        for kind in (SPEC, ['Orbital', 'OrbitalAlternative']):
            ids = [s for s in series if cc.loc[s].solution_type in kind]
            sw.loc[ids] = cc.loc[derange(ids)].values
        orbits.append(('swap', k, sw))
    for kind, f, oc in orbits:
        shift = f if kind == 'shift' else 0.0
        rows = []
        for s, tm in series.items():
            r = oc.loc[s].copy()
            r['t_periastron'] += shift * r.period
            rows.append(dict(source_id=s, solution_type=cc.loc[s].solution_type, n_chunks=len(tm), **T.ltte_fit(tm, r)))
        g = T.graded(pd.DataFrame(rows), oc, shift)
        g = g[g.grade.isin(['A', 'B'])].assign(trial=f'{kind}_{f}', on_detection=lambda x: x.source_id.isin(ab_ids))
        trials[f'{kind}_{f}'] = {'AB_spec': int(g.solution_type.isin(SPEC).sum()), 'AB_astro': int((~g.solution_type.isin(SPEC)).sum()),
                                 'A': int((g.grade == 'A').sum()), 'AB_robust': int(g.robust.sum()),
                                 'on_detections': int(g.on_detection.sum())}
        rows_all.append(g)
    nr = pd.concat(rows_all)
    nr.to_csv(HERE / 'null_detections.csv', index=False)
    nt = len(trials)
    mean = lambda m: float(m.sum()) / nt  # noqa: E731
    out = {'null': trials, 'null_n_trials': nt}
    tot = np.array([t['AB_spec'] + t['AB_astro'] for t in trials.values()])
    out['fa_AB_count'] = round(float(tot.mean()), 1)
    out['fa_AB_count_sd'] = round(float(tot.std(ddof=1)), 1)
    out['fa_AB'] = round(out['fa_AB_count'] / n['AB'], 3)
    out['fa_shift_count'] = round(float(np.mean([v['AB_spec'] + v['AB_astro'] for k, v in trials.items() if k.startswith('shift')])), 1)
    out['fa_swap_count'] = round(float(np.mean([v['AB_spec'] + v['AB_astro'] for k, v in trials.items() if k.startswith('swap')])), 1)
    out['fa_on_detections'] = round(mean(nr.on_detection), 1)
    out['fa_excl_det_count'] = round(mean(~nr.on_detection), 1)          # passes on series that are not true detections
    out['fa_excl_det'] = round(out['fa_excl_det_count'] / n['AB'], 3)
    # per subset (expected false alarms / systems in the catalogue)
    subsets = {}
    for name, sel_n, sel_c in (
            ('robust_A', lambda x: x.robust & (x.grade == 'A'), n['A_robust']),
            ('robust_B', lambda x: x.robust & (x.grade == 'B'), n['AB_robust'] - n['A_robust']),
            ('nonrobust_A', lambda x: ~x.robust & (x.grade == 'A'), n['grades']['A_spec'] + n['grades']['A_astro'] - n['A_robust']),
            ('nonrobust_B', lambda x: ~x.robust & (x.grade == 'B'), n['grades']['B_spec'] + n['grades']['B_astro'] - (n['AB_robust'] - n['A_robust'])),
            ('spectroscopic', lambda x: x.solution_type.isin(SPEC), n['AB_spec']),
            ('OrbitalAlternative', lambda x: x.solution_type == 'OrbitalAlternative', n['AB_orbalt'])):
        fa = mean(sel_n(nr))
        subsets[name] = {'fa': round(fa, 1), 'n': int(sel_c), 'rate': round(fa / max(sel_c, 1), 3)}
    out['fa_subsets'] = subsets
    out['fa_A_count'] = round(subsets['robust_A']['fa'] + subsets['nonrobust_A']['fa'], 1)
    out['fa_robust_count'] = round(subsets['robust_A']['fa'] + subsets['robust_B']['fa'], 1)
    out['fa_robust'] = round(out['fa_robust_count'] / n['AB_robust'], 3)
    return out


def fap(det, series, cc, n_orbits=1000):
    """Per-object false-alarm probability: fraction of random wrong orbits (half phase shifts uniform in 0.15-0.4 and
    0.6-0.85 of the period, half orbits of other systems of the same kind) with which the series still passes the
    detection criteria and the amplitude plausibility cut."""
    kinds = {k: [s for s in series if cc.loc[s].solution_type in sel] for k, sel in (('spec', SPEC), ('astro', ['Orbital', 'OrbitalAlternative']))}
    out = {}
    for s in det:
        tm, r0 = series[s], cc.loc[s]
        pool = [x for x in kinds['spec' if r0.solution_type in SPEC else 'astro'] if x != s]
        hits = 0
        for k in range(n_orbits):
            if k % 2 == 0:
                r = r0.copy()
                u = RNG.uniform(0.15, 0.65)
                r['t_periastron'] += (u if u < 0.4 else u + 0.2) * r.period
            else:
                r = cc.loc[pool[RNG.integers(len(pool))]].copy()
                r['semi_amplitude_primary'] = r0.semi_amplitude_primary if r0.solution_type in SPEC else r.semi_amplitude_primary
            hits += passes(T.ltte_fit(tm, r), r)
        out[s] = hits / n_orbits
    return out


def threshold_grid(series, cc, n, ab_ids):
    """True and wrong-orbit (four trials) counts for a grid of detection thresholds; groups >= 3 and plausibility kept."""
    fits = {}
    configs = [('true', 0, cc), ('shift', 0.25, cc), ('shift', 0.75, cc)]
    for k in range(2):
        sw = cc.copy()
        for kind in (SPEC, ['Orbital', 'OrbitalAlternative']):
            ids = [s for s in series if cc.loc[s].solution_type in kind]
            sw.loc[ids] = cc.loc[derange(ids)].values
        configs.append(('swap', k, sw))
    groups = {s: 1 + int((np.diff(np.sort(tm.t.values)) > 150).sum()) for s, tm in series.items()}
    for kind, f, oc in configs:
        rows = []
        for s, tm in series.items():
            r = oc.loc[s].copy()
            r['t_periastron'] += (f if kind == 'shift' else 0) * r.period
            fit_ = T.ltte_fit(tm, r)
            fM = 1.0361e-7 * (1 - r.eccentricity ** 2) ** 1.5 * r.semi_amplitude_primary ** 3 * r.period if r.solution_type in SPEC else np.nan
            A = abs(fit_['A'])
            plaus = (A * fM * (1 + A) ** 2 < 6) if cc.loc[s].solution_type in SPEC else (0.3 <= A <= 3)
            rows.append(dict(s=s, Asig=A / fit_['sA'], dq=fit_['chi2_quad'] - fit_['chi2_ltte'], red=fit_['chi2_ltte'] / max(fit_['dof'], 1),
                             ok=plaus and groups[s] >= 3 and len(tm) >= 5))
        fits[f'{kind}_{f}'] = pd.DataFrame(rows)
    grid = []
    for a in (4, 5, 6):
        for d in (16, 25, 36):
            for rr in (3, 5, 10):
                cnt = {k: int(((v.Asig > a) & (v.dq > d) & (v.red < rr) & v.ok).sum()) for k, v in fits.items()}
                fa = np.mean([v for k, v in cnt.items() if k != 'true_0'])
                grid.append(dict(Asig=a, dchi2=d, red=rr, true=cnt['true_0'], null=round(float(fa), 1),
                                 rate=round(float(fa) / max(cnt['true_0'], 1), 3)))
    g = pd.DataFrame(grid)
    g.to_csv(HERE / 'threshold_grid.csv', index=False)
    return g


def injection(series, cc, n_real=5):
    """Completeness: residuals of the full model of each series, resampled with random signs (wild bootstrap, so that
    no real signal remains and each realisation is new noise of the same size), plus a light-travel curve of given
    amplitude computed with the system's own Gaia orbit; then the full detection and grading."""
    out, perrow = {}, []
    for label, a_sp, a_as in (('typical', -0.76, 1.16), ('small', -0.5, 0.8)):
        rec = []
        for k in range(n_real):
            rows, inj = [], {}
            for s, tm in series.items():
                r = cc.loc[s]
                t, y, w = tm.t.values, tm.dt.values, 1 / tm.err.values ** 2
                z = T.zchunk(tm, r)
                X = np.c_[np.ones_like(t), t - t.mean(), z]
                p = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
                a = a_sp if r.solution_type in SPEC else a_as
                inj[s] = tm.assign(dt=(y - X @ p) * RNG.choice([-1, 1], len(t)) + a * z)
                rows.append(dict(source_id=s, solution_type=r.solution_type, n_chunks=len(tm), **T.ltte_fit(inj[s], r)))
            d = pd.DataFrame(rows)
            g = T.graded(d, cc, series=inj)
            g = g[g.grade.isin(['A', 'B'])]
            d['rec'] = d.source_id.isin(g.source_id)
            d['rob'] = d.source_id.isin(g[g.robust].source_id)
            rec.append(d.assign(real=k))
        d = pd.concat(rec)
        if label == 'typical':                         # per-system recovery, for the inclination selection function
            d.groupby('source_id').rec.mean().reset_index().to_csv(HERE / 'injection_rows.csv', index=False)
        d['delay'] = [abs(a_sp if cc.loc[s].solution_type in SPEC else a_as) * cc.loc[s].ltte_min for s in d.source_id]
        o = {'A_spec': a_sp, 'absA_astro': a_as, 'all': round(float(d.rec.mean()), 3), 'robust': round(float(d.rob.mean()), 3),
             'all_sd': round(float(d.groupby('real').rec.mean().std(ddof=1)), 4)}
        for name, sel in (('SB1', ['SB1']), ('AstroSpectroSB1', ['AstroSpectroSB1']), ('astrometric', ['Orbital', 'OrbitalAlternative'])):
            o[name] = round(float(d[d.solution_type.isin(sel)].rec.mean()), 3)
        o['by_delay'] = {f'{lo}-{hi}': round(float(d[d.delay.between(lo, hi, inclusive='left')].rec.mean()), 3)
                         for lo, hi in ((0, 4), (4, 8), (8, 16), (16, 1e3))}
        out[label] = o
    return out


def detection_rates(res, t, cat):
    """Observed detection rate per outer-solution type and per predicted-delay bin (fitted systems)."""
    fit = pd.DataFrame([res[s] for s in t.source_id if res.get(s, {}).get('A') is not None])
    ab = set(cat[cat.grade.isin(['A', 'B'])].source_id)
    fit['det'] = fit.source_id.isin(ab)
    out = {k: {'n': int((fit.solution_type == k).sum()), 'det': int(fit[fit.solution_type == k].det.sum())}
           for k in ('SB1', 'AstroSpectroSB1', 'Orbital', 'OrbitalAlternative')}
    out['by_predicted_delay'] = {f'{lo}-{hi}': round(float(fit[fit.ltte_min.between(lo, hi, inclusive='left')].det.mean()), 3)
                                 for lo, hi in ((0, 4), (4, 8), (8, 16), (16, 1e3))}
    return out


def czavalinga(res, c, cat):
    """The Gaia DR3 candidates of Czavalinga et al. (2023, VizieR J/A+A/670/A75): how many enter our test, the outcome,
    and the agreement of their DR3 outer period with the DR4 one for the systems we detect."""
    f = HERE / 'czavalinga2023.csv'
    if not f.exists():
        txt = subprocess.run(['curl', '-s', '-m', '120', 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/A%2BA/670/A75/table1'
                              '&-out=GaiaDR3,binPer,Per&-out.max=2000'], capture_output=True, text=True).stdout
        rows = [x.split('\t') for x in txt.splitlines() if x.strip()[:1].isdigit()]
        pd.DataFrame([(int(a), float(b), float(p)) for a, b, p in rows if a.strip().isdigit()],
                     columns=['source_id', 'P_in_dr3', 'P_out_dr3']).to_csv(f, index=False)
    z = pd.read_csv(f)
    ids = set(z.source_id)
    fitted = {s for s in ids if res.get(s, {}).get('A') is not None}
    ab = cat[cat.grade.isin(['A', 'B'])].set_index('source_id')
    hit = sorted(fitted & set(ab.index))
    cc = c.set_index('source_id')
    ratio = [cc.loc[s].period / z.set_index('source_id').loc[s].P_out_dr3 for s in hit]
    return {'n': len(ids), 'paired': len(ids & set(c.source_id)), 'tested': len(ids & set(res)), 'fitted': len(fitted),
            'AB': len(hit), 'P_ratio_dr4_dr3_q': q(ratio), 'P_within_10pct': int(np.sum(np.abs(np.array(ratio) - 1) < 0.1))}


def external(cat, cc):
    """Independent eclipse-timing outer orbits from the literature for systems in the catalogue: the Kepler LTTE
    solutions of Borkovits et al. (2016) and the eclipse-timing periods listed in the MSC (cached VizieR queries)."""
    f = HERE / 'external_validation.csv'
    if f.exists():
        return pd.read_csv(f)

    def get(url):
        t = subprocess.run(['curl', '-s', '-m', '60', url], capture_output=True, text=True).stdout
        return [x.split('\t') for x in t.splitlines() if x and not x.startswith('#') and x.strip() and not x.startswith('-')]
    rows = []
    ab = cat[cat.grade.isin(['A', 'B'])]
    for r in ab[ab.Borkovits16 == True].itertuples():  # noqa: E712
        kic = [x[0].strip() for x in get(f'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/MNRAS/455/4136/table2'
                                         f'&-c={r.ra}+{r.dec}&-c.rs=5&-out=KIC') if x[0].strip().isdigit()]
        for tab in ('table3', 'table4', 'table5'):
            for x in get(f'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/MNRAS/455/4136/{tab}&KIC={kic[0]}'
                         '&-out=KIC,P2,asin(i2),e2,omega2'):
                if x[0].strip() == kic[0]:
                    rows.append(dict(source_id=r.source_id, name=f'KIC {kic[0]}', ref='Borkovits et al. (2016), ' + tab,
                                     P_lit=float(x[1]), asini_lit_rsun=float(x[2]), e_lit=float(x[3]), w_lit=float(x[4])))
    for r in ab[ab.MSC == True].itertuples():  # noqa: E712
        wid = [x[0].strip() for x in get(f'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/ApJS/235/6/catalog'
                                         f'&-c={r.ra}+{r.dec}&-c.rs=5&-out=ID') if x and '+' in x[0] or (x and '-' in x[0][4:6])]
        if not wid:
            continue
        for x in get(f'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/ApJS/235/6/systems&ID={wid[0].replace("+", "%2B")}'
                     '&-out=ID,Type,Per,x_Per,Comm'):
            if len(x) < 5 or not x[1].strip().startswith('E*'):       # eclipse-timing (third-body) orbits only
                continue
            per = float(x[2]) * {'d': 1, 'y': 365.25, 'k': 365250}.get(x[3].strip(), np.nan)
            if not any(abs(per - rr['P_lit']) < 1 for rr in rows if rr['source_id'] == r.source_id):
                rows.append(dict(source_id=r.source_id, name=f'MSC {wid[0]}', ref=x[4].strip(), P_lit=per))
    d = pd.DataFrame(rows)
    o = cc.loc[d.source_id]
    A = ab.set_index('source_id').loc[d.source_id].A.values
    d['P_out_gaia'] = o.period.values
    d['e_gaia'] = o.eccentricity.values
    d['w_gaia'] = o.arg_periastron.values
    d['asini_ours_rsun'] = np.abs(A) * o.a1sini_au.values * 215.032
    d.to_csv(f, index=False)
    return d


def prior_variant(series, cc):
    """Variant: period, periastron time, eccentricity and argument of periastron free within their Gaia errors (Gaussian
    priors), with the true orbit and the orbit shifted by 1/4 and 3/4 period. Cached (about 10 min)."""
    f = HERE / 'prior_variant.json'
    if f.exists():
        return json.load(open(f))
    from scipy.optimize import least_squares
    import pyarrow.dataset as ds
    cols = ['source_id', 'solution_type', 'period_error', 't_periastron_error', 'eccentricity_error', 'arg_periastron_error']
    er = ds.dataset(T.NSS / 'NssTwoBodyOrbit', format='parquet').to_table(columns=cols).to_pandas()
    er = er[er.solution_type.isin(T.OUTER)].drop_duplicates('source_id').set_index('source_id')

    def fit(tm, r, e_, shift):
        y, s = tm.dt.values, tm.err.values
        t = tm.t.values
        g0 = np.array([r.period, r.t_periastron + shift * r.period, r.eccentricity, r.arg_periastron])
        sg = np.array([e_.period_error, e_.t_periastron_error, e_.eccentricity_error, e_.arg_periastron_error], float)
        sg = np.where(np.isfinite(sg) & (sg > 0), sg, [1e-6 * r.period, 1e-3, 1e-4, 1e-2])   # no error given: held fixed

        def z(par):
            rr = r.copy()
            rr['period'], rr['t_periastron'], rr['eccentricity'], rr['arg_periastron'] = par[0], par[1], np.clip(par[2], 0, 0.95), par[3]
            return T.zchunk(tm, rr)

        def resid(p):
            return np.r_[(y - p[0] - p[1] * (t - t.mean()) - p[2] * z(g0 + p[3:] * sg)) / s, p[3:]]
        X = np.c_[np.ones_like(t), t - t.mean(), z(g0)]
        p0 = np.r_[np.linalg.lstsq(X / s[:, None], y / s, rcond=None)[0], np.zeros(4)]
        sol = least_squares(resid, p0, method='lm')
        C = np.linalg.pinv(sol.jac.T @ sol.jac)
        chi_t = float(np.sum(sol.fun[:len(t)] ** 2))
        sF = float(np.sqrt(C[2, 2]))
        return sol.x[2], sF * np.sqrt(max(1.0, chi_t / max(len(t) - 3, 1))), sF, float(np.sum(sol.fun ** 2))

    out = {}
    for shift in (0.0, 0.25, 0.75):
        rows = []
        for s, tm in series.items():
            if s not in er.index:
                continue
            r = cc.loc[s]
            A, sA, sF, chi = fit(tm, r, er.loc[s], shift)
            qf = T.ltte_fit(tm, r)
            rows.append(dict(source_id=s, solution_type=r.solution_type, n_chunks=len(tm), A=A, sA=sA, sA_formal=sF, chi2_ltte=chi,
                             chi2_quad=qf['chi2_quad'], chi2_lin=qf['chi2_lin'], dof=len(tm) - 3))
        rr = cc.copy()
        g = T.graded(pd.DataFrame(rows), rr, shift)
        out[str(shift)] = int(g.grade.isin(['A', 'B']).sum())
    json.dump(out, open(f, 'w'))
    return out


def per_object(cat, cc, res):
    """Dynamical-to-light-travel amplitude ratio and the phase uncertainty of the Gaia orbit at the TESS epochs."""
    import pyarrow.dataset as ds
    er = ds.dataset(T.NSS / 'NssTwoBodyOrbit', format='parquet').to_table(
        columns=['source_id', 'solution_type', 'period_error', 't_periastron_error']).to_pandas()
    er = er[er.solution_type.isin(T.OUTER)].drop_duplicates('source_id').set_index('source_id')
    o = cc.loc[cat.source_id]
    sini = np.sin(np.radians(o.inclination.fillna(90).values))
    a_out = (3.0 * (o.period.values / 365.25) ** 2) ** (1 / 3)                 # au, for a 3 Msun system
    # Borkovits et al. (2016): A_dyn ~ (1/2pi) (m_C/m_ABC) P_in^2/P_out (1-e^2)^-3/2 ; A_LTTE ~ (m_C/m_ABC) a_out sin i / c
    a_dyn = cat.P_in.values ** 2 / (2 * np.pi * o.period.values * (1 - o.eccentricity.values ** 2) ** 1.5)
    a_lt = a_out * sini * T.LTD
    tm_mid = np.array([np.mean(pd.read_csv(T.OUT / 'timing' / f'{s}.csv').t) for s in cat.source_id])
    e = er.reindex(cat.source_id)
    dt = tm_mid - (T.GAIA_T0 + o.t_periastron.values)
    sphi = np.sqrt((e.t_periastron_error.values / o.period.values) ** 2 + (dt * e.period_error.values / o.period.values ** 2) ** 2)
    return pd.DataFrame({'source_id': cat.source_id.values, 'dyn_ratio': a_dyn / a_lt, 'sigma_phase': sphi})


def inclination(c, cat, res):
    """Edge-on excess of outer orbits around eclipsing binaries: control = all DR4 orbits of the type without an
    eclipsing pairing, reweighted to the pairings in period, significance, parallax and eccentricity. Effect sizes with
    bootstrap intervals; dependence on period ratio and eclipse depth; the timing detections against the matched
    control weighted by the injection completeness at each inclination; and DR4 variables that do not eclipse."""
    from scipy import stats
    import pyarrow.dataset as ds
    cols = ['source_id', 'solution_type', 'period', 'significance', 'parallax', 'eccentricity', 'inclination', 'inclination_error']
    o = ds.dataset(T.NSS / 'NssTwoBodyOrbit', format='parquet').to_table(columns=cols).to_pandas()
    key = lambda d: (np.floor(np.log10(d.period) / 0.1).astype(int).astype(str) + '_' + np.floor(np.log10(d.significance) / 0.1).astype(int).astype(str)  # noqa: E731
                     + '_' + np.floor(np.log10(d.parallax) / 0.15).astype(int).astype(str) + '_' + np.floor(d.eccentricity / 0.1).astype(int).astype(str))
    cosv = lambda d: np.abs(np.cos(np.radians(d.inclination.values)))  # noqa: E731
    out, rows = {}, []

    def summary(x, ctrl_key, ctrl_x, sub):
        kp = key(sub)
        w = ctrl_key.map(kp.value_counts() / ctrl_key.value_counts()).fillna(0).values
        m = RNG.choice(ctrl_x[w > 0], 200000, p=w[w > 0] / w[w > 0].sum())
        boot = np.array([(lambda b: (np.mean(b < 0.1), np.median(b)))(RNG.choice(x, len(x))) for _ in range(500)])
        D = stats.ks_2samp(x, m).statistic
        Db = [stats.ks_2samp(RNG.choice(x, len(x)), m[:50000]).statistic for _ in range(100)]
        return {'n': len(x), 'median': round(float(np.median(x)), 3), 'low': round(float(np.mean(x < 0.1)), 3),
                'low_ci': [round(float(v), 3) for v in np.percentile(boot[:, 0], [2.5, 97.5])],
                'm_median': round(float(np.median(m)), 3), 'm_low': round(float(np.mean(m < 0.1)), 3),
                'excess': round(float(np.mean(x < 0.1) - np.mean(m < 0.1)), 3),
                'D': round(float(D), 3), 'D_ci': [round(float(v), 3) for v in np.percentile(Db, [2.5, 97.5])]}, m

    for kind in ('Orbital', 'AstroSpectroSB1'):
        a = o[(o.solution_type == kind) & o.inclination.notna() & (o.parallax > 0) & (o.significance > 0)].drop_duplicates('source_id')
        pair = a[a.source_id.isin(c[c.solution_type == kind].source_id)].merge(c[['source_id', 'P_in']], on='source_id')
        ctrl = a[~a.source_id.isin(c.source_id)]
        kc, xc = key(ctrl), cosv(ctrl)
        res_k, m = summary(cosv(pair), kc, xc, pair)
        res_k['control_raw_median'] = round(float(np.median(xc)), 3)
        res_k['control_raw_low'] = round(float(np.mean(xc < 0.1)), 3)
        res_k['control_n'] = len(ctrl)
        rows += [pd.DataFrame({'kind': kind, 'set': 'matched_control', 'abs_cos_i': np.round(m[::10], 4)}),
                 pd.DataFrame({'kind': kind, 'set': 'pairings', 'abs_cos_i': np.round(cosv(pair), 4)})]
        if kind == 'Orbital':
            ratio = pair.period / pair.P_in
            res_k['by_ratio'] = {f'{lo}-{hi}': summary(cosv(pair[ratio.between(lo, hi, inclusive='left')]), kc, xc,
                                                        pair[ratio.between(lo, hi, inclusive='left')])[0]
                                 for lo, hi in ((5, 300), (300, 1000), (1000, 1e9))}
            sg = pair.significance
            res_k['by_significance'] = {name: summary(cosv(pair[sel]), kc, xc, pair[sel])[0] for name, sel in
                                        (('low', sg < sg.median()), ('high', sg >= sg.median()), ('top', sg >= sg.quantile(0.75)))}
            dep = pair.source_id.map(lambda s: res.get(s, {}).get('depth', np.nan))
            pdp = pair.assign(depth=dep)
            pdp = pdp[pdp.depth > 0]
            qs = pdp.depth.quantile([1 / 3, 2 / 3]).values
            res_k['by_depth'] = {name: summary(cosv(pdp[sel]), kc, xc, pdp[sel])[0] for name, sel in
                                 (('shallow', pdp.depth < qs[0]), ('medium', (pdp.depth >= qs[0]) & (pdp.depth < qs[1])),
                                  ('deep', pdp.depth >= qs[1]))}
            res_k['depth_terciles'] = [round(float(v), 4) for v in qs]
            # timing detections against the matched control weighted by the completeness at each |cos i| (injection)
            det = pair[pair.source_id.isin(cat[cat.grade.isin(['A', 'B'])].source_id)]
            inj = pd.read_csv(HERE / 'injection_rows.csv')
            inj = inj.merge(pair[['source_id', 'inclination']], on='source_id')
            bins = np.linspace(0, 1, 11)
            comp = np.array([inj[(np.abs(np.cos(np.radians(inj.inclination))) >= lo) & (np.abs(np.cos(np.radians(inj.inclination))) < hi)].rec.mean()
                             for lo, hi in zip(bins[:-1], bins[1:])])
            mw = RNG.choice(m, 200000, p=(lambda wt: wt / wt.sum())(comp[np.minimum((m * 10).astype(int), 9)]))
            xd = cosv(det)
            res_k['detections'] = {'n': len(xd), 'median': round(float(np.median(xd)), 3), 'low': round(float(np.mean(xd < 0.1)), 3),
                                   'expected_median': round(float(np.median(mw)), 3), 'expected_low': round(float(np.mean(mw < 0.1)), 3),
                                   'ks_p_vs_expected': float(stats.ks_2samp(xd, mw).pvalue), 'completeness_by_cos': [round(float(v), 3) for v in comp]}
        out[kind] = res_k
    # DR4 variables that do not eclipse (Gaia vari_classifier_result x Orbital solutions, queried by var_tap.py)
    f = HERE / 'var_orbits.csv'
    if f.exists():
        v = pd.read_csv(f)
        v = v[v.inclination.notna() & (v.parallax > 0) & (v.significance > 0) & ~v.source_id.isin(c.source_id)].drop_duplicates('source_id')
        a = o[(o.solution_type == 'Orbital') & o.inclination.notna() & (o.parallax > 0) & (o.significance > 0)].drop_duplicates('source_id')
        ctrl = a[~a.source_id.isin(c.source_id) & ~a.source_id.isin(v.source_id)]
        kc, xc = key(ctrl), cosv(ctrl)
        groups = {'eclipsing': ['ECL'], 'ellipsoidal': ['ELL'], 'long-period': ['LPV'], 'young stellar objects': ['YSO'],
                  'pulsating': ['DSCT|SXPHE', 'SPB', 'BCEP', 'GDOR', 'CEP', 'RR'], 'rotational and active': ['SOLARLIKE', 'RS']}
        cls = v.classifier_best_class_name.str.upper()
        out['variables'] = {name: summary(cosv(v[cls.isin(lab)]), kc, xc, v[cls.isin(lab)])[0]
                            for name, lab in groups.items() if cls.isin(lab).sum() >= 50}
        out['variables_classes'] = cls.value_counts().head(25).to_dict()
    pd.concat(rows).to_csv(HERE / 'incl_cos.csv', index=False)
    return out


# --------------------------------------------------------------------------------------------------------- main
def main():
    c, res, cat = load()
    n = {}
    n['candidates'] = len(c)
    n['cand_route'] = c.route.value_counts().to_dict()
    n['cand_outer'] = c.solution_type.value_counts().to_dict()
    t = tested(c)
    n['tested'] = len(t)
    n['tested_spec'] = int(t.solution_type.isin(SPEC).sum())
    n['tested_astro'] = n['tested'] - n['tested_spec']
    out = {'fitted': 0, 'no_lc': 0, 'few_chunks': 0, 'no_usable_chunk': 0, 'crash': 0}
    for s in t.source_id:
        r = res.get(s, {})
        if r.get('A') is not None:
            out['fitted'] += 1
        elif 'no usable' in r.get('error', ''):
            out['no_usable_chunk'] += 1
        elif r.get('error'):
            out['crash'] += 1
        elif r.get('n_chunks', 0) == 0:
            out['no_lc'] += 1
        else:
            out['few_chunks'] += 1
    n['tess'] = out
    fit = pd.DataFrame([res[s] for s in t.source_id if res.get(s, {}).get('A') is not None])
    n['fitted_spec'] = int(fit.solution_type.isin(SPEC).sum())
    n['fitted_astro'] = len(fit) - n['fitted_spec']
    n['fit_chunks_median'] = float(fit.n_chunks.median())
    n['fit_span_median_d'] = float(fit.span_d.median())
    n['edge_dropped_chunks'] = int(sum(res[s].get('n_edge', 0) for s in t.source_id if s in res))
    n['edge_systems'] = int(sum(res[s].get('n_edge', 0) > 0 for s in fit.source_id))

    spec = cat.solution_type.isin(SPEC)
    n['strong'] = len(cat)
    n['grades'] = {f'{g}_{k}': int(((cat.grade == g) & (spec if k == 'spec' else ~spec)).sum()) for g in 'ABC' for k in ('spec', 'astro')}
    ab = cat[cat.grade.isin(['A', 'B'])].copy()
    abs_ = ab.solution_type.isin(SPEC)
    n['AB'] = len(ab)
    n['AB_robust'] = int(ab.robust.sum())
    n['A_robust'] = int((ab.robust & (ab.grade == 'A')).sum())
    n['AB_dev_fail'] = int((ab.jk_max_dev >= 3).sum())
    n['AB_spec'] = int(abs_.sum())
    n['AB_astro'] = int((~abs_).sum())
    n['AB_orbalt'] = int((ab.solution_type == 'OrbitalAlternative').sum())
    n['AB_three_groups'] = int((ab.groups == 3).sum())
    n['AB_three_groups_robust'] = int(((ab.groups == 3) & ab.robust).sum())
    n['xmatch_AB'] = {k: int((ab[k] == True).sum()) for k in T.CATS}  # noqa: E712
    n['xmatch_AB_tess_union'] = int(((ab.Prsa22 == True) | (ab.Kostov25 == True)).sum())  # noqa: E712
    n['known_AB'] = int(ab.known_triple.sum())
    new = ab[~ab.known_triple]
    n['new_AB'] = len(new)
    n['new_A'] = int((new.grade == 'A').sum())
    n['new_B'] = int((new.grade == 'B').sum())
    n['new_robust'] = int(new.robust.sum())
    n['new_spec'] = int(new.solution_type.isin(SPEC).sum())
    n['new_oba'] = int(new.oba.sum())
    n['AB_no_dr3'] = int(ab.phot_g_mean_mag.isna().sum())

    cc = c.set_index('source_id')
    o = cc.loc[ab.source_id]
    ab['P_out'], ab['e_out'], ab['i_out'] = o.period.values, o.eccentricity.values, o.inclination.values
    ab['delay_min'] = ab.A.abs() * o.ltte_min.values
    for k, v in (('P_in_q', ab.P_in), ('P_out_q', ab.P_out), ('ratio_q', ab.P_out / ab.P_in), ('e_out_q', ab.e_out),
                 ('delay_q', ab.delay_min), ('G_q', ab.phot_g_mean_mag), ('dist_pc_q', 1000 / ab.parallax_dr3),
                 ('teff_q', ab.teff_gspphot.fillna(ab.teff_esphs)), ('A_spec_q', ab.A[abs_]), ('absA_astro_q', ab.A[~abs_].abs()),
                 ('M_EB_sin3i_q', ab.M_EB_sin3i[abs_]), ('M3_sin3i_q', ab.M1_sin3i[abs_]), ('a_EB_q', ab.a_EB_au[~abs_]),
                 ('f_EB_q', ab.f_EB[~abs_]), ('MG_astro_q', (ab.phot_g_mean_mag + 5 * np.log10(ab.parallax_dr3 / 100))[~abs_])):
        n[k] = q(v)
    n['A_spec_neg'] = int((ab.A[abs_] < 0).sum())
    n['A_spec_minmax'] = [round(float(ab.A[abs_].min()), 2), round(float(ab.A[abs_].max()), 2)]
    n['A_astro_neg'] = int((ab.A[~abs_] < 0).sum())
    n['absA_astro_lt1'] = int((ab.A[~abs_].abs() < 1).sum())
    asp = (ab.solution_type == 'AstroSpectroSB1').values
    s3 = np.sin(np.radians(ab.i_out.values)) ** 3
    n['n_astrospectro_AB'] = int(asp.sum())
    n['M_EB_true_q'] = q((ab.M_EB_sin3i.values / s3)[asp])
    n['M3_true_q'] = q((ab.M1_sin3i.values / s3)[asp])
    a0 = o.semi_major_axis.values / o.parallax.values
    mt_faint = a0 ** 3 / (ab.P_out.values / 365.25) ** 2 * (1 + ab.A.abs().values) ** 3
    n['Mtot_faintpair_q'] = q(mt_faint[~abs_.values])
    n['Mtot_faintpair_lt1'] = round(float(np.mean(mt_faint[~abs_.values] < 1)), 2)

    series = {s: tm for s in fit.source_id if len(tm := pd.read_csv(T.OUT / 'timing' / f'{s}.csv').dropna(subset=['t', 'dt', 'err'])) >= 4}
    ab_ids = set(ab.source_id)
    n.update(null_tests(series, cc, n, ab_ids))
    n['sampling'] = {'n': len(series), 'ge3': int(sum(1 + int((np.diff(np.sort(tm.t.values)) > 150).sum()) >= 3 for tm in series.values())),
                     'ge4': int(sum(1 + int((np.diff(np.sort(tm.t.values)) > 150).sum()) >= 4 for tm in series.values()))}
    grid = threshold_grid(series, cc, n, ab_ids)
    n['grid_rate_range'] = [float(grid.rate.min()), float(grid.rate.max())]
    n['injection'] = injection(series, cc)
    n['detection_rates'] = detection_rates(res, t, cat)
    n['czavalinga'] = czavalinga(res, c, cat)
    n['prior_variant'] = prior_variant(series, cc)
    po = per_object(cat, cc, res)
    fp = fap(list(cat.source_id), series, cc)
    cat = cat.merge(po, on='source_id').assign(fap=lambda x: x.source_id.map(fp))
    cat['scaled_ok'] = (cat.dq / cat.red.clip(lower=1)) > 25
    ab = ab.merge(cat[['source_id', 'dyn_ratio', 'sigma_phase', 'fap', 'scaled_ok']], on='source_id')
    n['fap_q'] = q(ab.fap)
    n['fap_lt_001'] = int((ab.fap < 0.01).sum())
    n['fap_lt_005'] = int((ab.fap < 0.05).sum())
    n['fap_robust_A_q'] = q(ab[ab.robust & (ab.grade == 'A')].fap)
    n['dyn_gt_03'] = int((ab.dyn_ratio > 0.3).sum())
    n['dyn_gt_1'] = int((ab.dyn_ratio > 1).sum())
    n['sigma_phase_q'] = q(ab.sigma_phase)
    n['sigma_phase_gt_01'] = int((ab.sigma_phase > 0.1).sum())
    n['scaled_ok'] = int(ab.scaled_ok.sum())
    nr = pd.read_csv(HERE / 'null_detections.csv')
    n['scaled_ok_null'] = round(float(((nr.dq / nr.red.clip(lower=1)) > 25).sum()) / n['null_n_trials'], 1)
    ext = external(cat, cc)
    n['external'] = ext.to_dict(orient='records')
    n['inclination'] = inclination(c, cat, res)
    keep = ['grade', 'solution_type', 'P_in', 'P_out', 'e_out', 'i_out', 'A', 'sA', 'M_EB_sin3i', 'M1_sin3i', 'groups',
            'phot_g_mean_mag', 'parallax_dr3', 'robust', 'dyn_ratio', 'fap']
    n['notable'] = {str(s): ab.set_index('source_id').loc[s, keep].to_dict()
                    for s in (3186122738649706240, 5307540956005282560, 6148808535395675648, 2009385266730139264) if s in set(ab.source_id)}
    cpt = ab.sort_values('P_out').iloc[0]
    n['compact'] = {'source_id': int(cpt.source_id), 'P_out': float(cpt.P_out), 'dyn_ratio': float(cpt.dyn_ratio)}
    public(cat, cc, fit, series)
    json.dump(n, open(HERE / 'numbers.json', 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    tables(ab, grid, ext, n)
    latex(n)
    print(json.dumps({k: n[k] for k in ('AB', 'AB_robust', 'fa_AB_count', 'fa_excl_det_count', 'fa_robust', 'new_AB')}, indent=1))


def public(cat, cc, fit, series):
    """triples_catalog.csv (all detections), ltte_all_fits.csv (every fitted system) and timing_all.csv.gz."""
    o = cc.loc[cat.source_id]
    tic = [(T.OUT / 'lc' / str(s) / 'done').read_text().strip() for s in cat.source_id]
    p = pd.DataFrame({
        'gaia_dr4_source_id': cat.source_id, 'tic': [int(x) for x in tic], 'ra': cat.ra.round(6), 'dec': cat.dec.round(6),
        'G_dr3': cat.phot_g_mean_mag.round(3), 'teff_dr3': cat.teff_gspphot.fillna(cat.teff_esphs).round(0),
        'outer_solution': cat.solution_type, 'P_in_d': cat.P_in.round(6), 'P_out_d': o.period.values.round(3),
        'e_out': o.eccentricity.values.round(3), 'omega_out_deg': o.arg_periastron.values.round(2),
        't_periastron_bjd': (T.GAIA_T0 + 2457000 + o.t_periastron.values).round(3), 'i_out_deg': o.inclination.values.round(1),
        'predicted_ltte_min': o.ltte_min.values.round(3), 'A': cat.A.round(4), 'sigma_A': cat.sA.round(4),
        'n_times': cat.n_chunks, 'epoch_groups': cat.groups, 'phase_coverage': cat.cover, 'chi2_lin': cat.chi2_lin.round(2),
        'chi2_quad': cat.chi2_quad.round(2), 'chi2_ltte': cat.chi2_ltte.round(2), 'dof': cat.dof, 'grade': cat.grade,
        'flag_few_groups': cat.groups < 3,
        'flag_implausible_A': cat.grade.eq('C') & (cat.groups >= 3),
        'jk_min_sig': cat.jk_min_sig.round(2), 'jk_max_dev': cat.jk_max_dev.round(2), 'robust': cat.robust,
        'fap': cat.fap.round(4), 'scaled_dchi2_ok': cat.scaled_ok, 'dyn_ratio': cat.dyn_ratio.round(3),
        'sigma_phase': cat.sigma_phase.round(3),
        'M_EB_sin3i': cat.M_EB_sin3i.round(3), 'M3_sin3i': cat.M1_sin3i.round(3), 'a_EB_au': cat.a_EB_au.round(3),
        'f_EB': cat.f_EB.round(4), 'known_multiple': cat.known_triple, 'oba_teff': cat.oba})
    for k in T.CATS:
        p[f'in_{k}'] = cat[k]
    p.sort_values(['grade', 'gaia_dr4_source_id']).to_csv(HERE / 'triples_catalog.csv', index=False)
    allfit = fit.merge(cc[['ra', 'dec', 'period', 'eccentricity', 'inclination']].reset_index(), on='source_id', how='left')
    allfit['fail'] = ['' if (abs(r.A) / r.sA > 5 and r.chi2_quad - r.chi2_ltte > 25 and r.chi2_ltte / max(r.dof, 1) < 5) else
                      ''.join(c_ for c_, bad in (('S', abs(r.A) / r.sA <= 5), ('Q', r.chi2_quad - r.chi2_ltte <= 25),
                                                  ('R', r.chi2_ltte / max(r.dof, 1) >= 5)) if bad) for r in allfit.itertuples()]
    allfit[['source_id', 'ra', 'dec', 'solution_type', 'P_in', 'period', 'eccentricity', 'inclination', 'ltte_min', 'n_chunks',
            'span_d', 'A', 'sA', 'chi2_lin', 'chi2_quad', 'chi2_ltte', 'dof', 'fail']].rename(
        columns={'source_id': 'gaia_dr4_source_id', 'period': 'P_out', 'eccentricity': 'e_out', 'inclination': 'i_out',
                 'ltte_min': 'predicted_ltte_min'}).round(5).to_csv(HERE / 'ltte_all_fits.csv', index=False)
    pd.concat([tm.assign(gaia_dr4_source_id=s) for s, tm in series.items()])[
        ['gaia_dr4_source_id', 't', 'dt', 'err', 'n', 't0', 't1', 'seg']].to_csv(HERE / 'timing_all.csv.gz', index=False)


def tables(ab, grid, ext, n):
    """Appendix tables: spectroscopic systems, best astrometric systems, threshold grid, external comparison, nulls."""
    sym = lambda r: (r'$\star$' if r.known_triple else '') + (r'$^\dagger$' if r.robust else '')  # noqa: E731
    gfmt = lambda v: f'{v:.1f}' if np.isfinite(v) else '--'  # noqa: E731
    lines = []
    for r in ab[ab.solution_type.isin(SPEC)].sort_values('P_out').itertuples():
        if r.solution_type == 'AstroSpectroSB1':
            s3 = np.sin(np.radians(r.i_out)) ** 3
            mass = f'{r.i_out:.0f} & {r.M_EB_sin3i / s3:.2f} & {r.M1_sin3i / s3:.2f}'
        else:
            mass = f'-- & {r.M_EB_sin3i:.2f}$^s$ & {r.M1_sin3i:.2f}$^s$'
        lines.append(f'{r.source_id}{sym(r)} & {gfmt(r.phot_g_mean_mag)} & {r.P_in:.4f} & {r.P_out:.0f} & {r.e_out:.2f} & '
                     f'${r.A:.3f}\\pm{r.sA:.3f}$ & {mass} & {r.fap:.3f} & {r.grade} \\\\')
    (HERE / 'table_spec.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')     # \bottomrule cannot follow \input
    lines = []
    for r in ab[~ab.solution_type.isin(SPEC) & (ab.grade == 'A') & ab.robust].sort_values('fap').head(20).itertuples():
        lines.append(f'{r.source_id}{sym(r)} & {gfmt(r.phot_g_mean_mag)} & {r.P_in:.4f} & {r.P_out:.0f} & {r.e_out:.2f} & '
                     f'${abs(r.A):.3f}\\pm{r.sA:.3f}$ & {r.a_EB_au:.2f} & {r.f_EB:.3f} & {r.fap:.3f} \\\\')
    (HERE / 'table_astro.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')
    lines = [f"{int(r.Asig)} & {int(r.dchi2)} & {int(r.red)} & {int(r.true)} & {r.null:.1f} & {100 * r.rate:.0f} \\\\" for r in grid.itertuples()]
    (HERE / 'table_grid.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')
    table_external(ext)
    rows = []
    for name, tr in n['null'].items():
        kind, f = name.split('_')
        lab = f'orbit shifted by {float(f):.2f}\\,$P_{{\\rm out}}$' if kind == 'shift' else f'orbits exchanged (draw {int(f) + 1})'
        rows.append(f"{lab} & {tr['AB_spec']} & {tr['AB_astro']} & {tr['A']} & {tr['AB_robust']} & {tr['on_detections']} \\\\")
    m = lambda k: np.mean([v[k] for v in n['null'].values()])  # noqa: E731
    rows += ['\\midrule', f"mean of {n['null_n_trials']} trials & {m('AB_spec'):.1f} & {m('AB_astro'):.1f} & {m('A'):.1f} & {m('AB_robust'):.1f} & {m('on_detections'):.1f} \\\\",
             f"true orbits & {n['AB_spec']} & {n['AB_astro']} & {n['grades']['A_spec'] + n['grades']['A_astro']} & {n['AB_robust']} & -- \\\\"]
    (HERE / 'table_null.tex').write_text('\n'.join(rows) + '\n\\bottomrule\n')


def table_external(ext):
    """Table of independent eclipse-timing outer orbits (names and references as in the MSC and Borkovits et al. 2016)."""
    names = {'MSC 19293+3024': 'V401 Cyg', 'MSC 21585-5901': 'BG Ind', 'MSC 19409+3955': 'KIC 4848423'}
    refs = {'2015AJ....150..178G': 'G15'}
    lines = []
    for r in ext.itertuples():
        name = names.get(r.name, r.name)
        ref = 'B16' if r.ref.startswith('Borkovits') else ('MSC, ' + refs[r.ref] if r.ref in refs else 'MSC')
        full = np.isfinite(r.asini_lit_rsun)
        extra = (f' & {r.asini_lit_rsun:.0f} & {r.asini_ours_rsun:.0f} & {r.e_lit:.2f} & {r.e_gaia:.2f} & {r.w_lit:.0f} & {r.w_gaia:.0f}'
                 if full else ' & -- & -- & -- & -- & -- & --')
        lines.append(f'{name} & {r.P_lit:.0f} & {r.P_out_gaia:.0f}{extra} & {ref} \\\\')
    (HERE / 'table_external.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')


def latex(n):
    """numbers.tex: one macro per number quoted in the text."""
    def k(x):                                     # 16741 -> 16\,741
        return f'{int(round(x)):,}'.replace(',', '\\,')
    pct = lambda x: f'{100 * x:.0f}'  # noqa: E731
    pct1 = lambda x: f'{100 * x:.1f}'  # noqa: E731
    g, t, cz, inj, inc, fs = n['grades'], n['tess'], n['czavalinga'], n['injection'], n['inclination'], n['fa_subsets']
    dr = n['detection_rates']
    m = {
        'Ncand': k(n['candidates']), 'NnssEB': k(n['cand_route']['nss_eb']), 'Nvari': k(n['cand_route']['vari_eb']),
        'NOrb': k(n['cand_outer']['Orbital']), 'NOrbAlt': k(n['cand_outer']['OrbitalAlternative']),
        'NSBone': k(n['cand_outer']['SB1']), 'NASB': k(n['cand_outer']['AstroSpectroSB1']),
        'Ntested': k(n['tested']), 'Nnolc': k(t['no_lc']), 'Nfewonly': k(t['few_chunks']), 'Nnochunk': k(t['no_usable_chunk']),
        'Ncrash': k(t['crash']), 'Nfit': k(n['fitted_spec'] + n['fitted_astro']), 'Nfitspec': k(n['fitted_spec']),
        'Nfitastro': k(n['fitted_astro']), 'medchunks': k(n['fit_chunks_median']), 'medspan': k(round(n['fit_span_median_d'], -1)),
        'Nedge': k(n['edge_dropped_chunks']), 'Nedgesys': k(n['edge_systems']),
        'Ngethree': k(n['sampling']['ge3']), 'Ngefour': k(n['sampling']['ge4']),
        'Nstrong': k(n['strong']), 'NA': k(g['A_spec'] + g['A_astro']), 'NAspec': k(g['A_spec']), 'NAastro': k(g['A_astro']),
        'NB': k(g['B_spec'] + g['B_astro']), 'NBspec': k(g['B_spec']), 'NBastro': k(g['B_astro']),
        'NC': k(g['C_spec'] + g['C_astro']), 'NCspec': k(g['C_spec']), 'NCastro': k(g['C_astro']),
        'NAB': k(n['AB']), 'NABspec': k(n['AB_spec']), 'NABastro': k(n['AB_astro']), 'NABorbalt': k(n['AB_orbalt']),
        'Nrobust': k(n['AB_robust']), 'NArobust': k(n['A_robust']), 'Ndevfail': k(n['AB_dev_fail']),
        'Nthree': k(n['AB_three_groups']), 'Nthreerob': k(n['AB_three_groups_robust']),
        'Ntrials': k(n['null_n_trials']), 'faAB': f"{n['fa_AB_count']:.0f}", 'faABsd': f"{n['fa_AB_count_sd']:.0f}",
        'faABpct': pct(n['fa_AB']), 'faExcl': f"{n['fa_excl_det_count']:.0f}", 'faExclpct': pct(n['fa_excl_det']),
        'faOnDet': f"{n['fa_on_detections']:.0f}", 'faShift': f"{n['fa_shift_count']:.0f}", 'faSwap': f"{n['fa_swap_count']:.0f}",
        'faA': f"{n['fa_A_count']:.0f}", 'faRob': f"{n['fa_robust_count']:.0f}", 'faRobpct': pct(n['fa_robust']),
        'faRobA': f"{fs['robust_A']['fa']:.0f}", 'faRobApct': pct(fs['robust_A']['rate']),
        'faNonRobApct': pct(fs['nonrobust_A']['rate']), 'faNonRobBpct': pct(fs['nonrobust_B']['rate']),
        'faRobBpct': pct(fs['robust_B']['rate']), 'faSpec': f"{fs['spectroscopic']['fa']:.0f}",
        'faOrbAltpct': pct(fs['OrbitalAlternative']['rate']),
        'gridlo': pct(n['grid_rate_range'][0]), 'gridhi': pct(n['grid_rate_range'][1]),
        'fapmed': f"{n['fap_q'][1]:.3f}", 'faplowone': k(n['fap_lt_001']), 'faplowfive': k(n['fap_lt_005']),
        'faprobAmed': f"{n['fap_robust_A_q'][1]:.3f}",
        'Nscaled': k(n['scaled_ok']), 'Nscalednull': f"{n['scaled_ok_null']:.0f}",
        'Ndynthree': k(n['dyn_gt_03']), 'Ndynone': k(n['dyn_gt_1']), 'sphimed': f"{n['sigma_phase_q'][1]:.3f}",
        'Nsphi': k(n['sigma_phase_gt_01']),
        'Nprior': k(n['prior_variant']['0.0']), 'Npriornull': k((n['prior_variant']['0.25'] + n['prior_variant']['0.75']) / 2),
        'priorpct': pct((n['prior_variant']['0.25'] + n['prior_variant']['0.75']) / 2 / n['prior_variant']['0.0']),
        'faquarterpct': pct(np.mean([n['null']['shift_0.25']['AB_spec'] + n['null']['shift_0.25']['AB_astro'],
                                     n['null']['shift_0.75']['AB_spec'] + n['null']['shift_0.75']['AB_astro']]) / n['AB']),
        'compl': pct1(inj['typical']['all']), 'complsd': pct1(inj['typical']['all_sd']), 'complsmall': pct1(inj['small']['all']),
        'complrob': pct1(inj['typical']['robust']), 'complSBone': pct1(inj['typical']['SB1']), 'complASB': pct1(inj['typical']['AstroSpectroSB1']),
        'complastro': pct1(inj['typical']['astrometric']),
        'compldelaylo': pct1(inj['typical']['by_delay']['0-4']), 'compldelayhi': pct1(inj['typical']['by_delay']['16-1000.0']),
        'detrate': pct1((n['AB'] - n['fa_AB_count']) / (n['fitted_spec'] + n['fitted_astro'])),
        'detSBone': pct1(dr['SB1']['det'] / dr['SB1']['n']), 'detASB': pct1(dr['AstroSpectroSB1']['det'] / dr['AstroSpectroSB1']['n']),
        'detastro': pct1((dr['Orbital']['det'] + dr['OrbitalAlternative']['det']) / (dr['Orbital']['n'] + dr['OrbitalAlternative']['n'])),
        'Czn': k(cz['n']), 'Czpaired': k(cz['paired']), 'Czfit': k(cz['fitted']), 'CzAB': k(cz['AB']), 'Czpct': pct(cz['AB'] / cz['fitted']),
        'Czten': k(cz['P_within_10pct']),
        'Nknown': k(n['known_AB']), 'Nnew': k(n['new_AB']), 'NnewA': k(n['new_A']), 'NnewB': k(n['new_B']), 'Nnewrob': k(n['new_robust']),
        'Nnewspec': k(n['new_spec']), 'Nnewoba': k(n['new_oba']), 'NVSX': k(n['xmatch_AB']['VSX']),
        'NTESScat': k(n['xmatch_AB_tess_union']), 'NMSC': k(n['xmatch_AB']['MSC']), 'NCz': k(n['xmatch_AB']['Czavalinga23']),
        'NSBnine': k(n['xmatch_AB']['SB9']), 'NWDS': k(n['xmatch_AB']['WDS']), 'NBork': k(n['xmatch_AB']['Borkovits16']),
        'NASBab': k(n['n_astrospectro_AB']), 'NAneg': k(n['A_astro_neg']), 'NApos': k(n['AB_astro'] - n['A_astro_neg']),
        'NAltone': k(n['absA_astro_lt1']), 'faintlow': pct(n['Mtot_faintpair_lt1']),
        'Aspecmin': f"{n['A_spec_minmax'][0]:.2f}", 'Aspecmax': f"{n['A_spec_minmax'][1]:.2f}",
    }
    f1 = lambda v: f'{v:.1f}'  # noqa: E731
    f2 = lambda v: f'{v:.2f}'  # noqa: E731
    r10 = lambda v: k(round(v, -1))  # noqa: E731
    nt = n['notable']
    m.update({'PinLo': f2(n['P_in_q'][0]), 'PinMed': f2(n['P_in_q'][1]), 'PinHi': f1(n['P_in_q'][2]),
              'PoutLo': r10(n['P_out_q'][0]), 'PoutMed': r10(n['P_out_q'][1]), 'PoutHi': r10(n['P_out_q'][2]),
              'ratioLo': k(round(n['ratio_q'][0], -2)), 'ratioHi': k(round(n['ratio_q'][2], -2)),
              'delayLo': f"{n['delay_q'][0]:.0f}", 'delayHi': f"{n['delay_q'][2]:.0f}", 'GLo': f1(n['G_q'][0]), 'GHi': f1(n['G_q'][2]),
              'distLo': f1(n['dist_pc_q'][0] / 1000), 'distHi': f1(n['dist_pc_q'][2] / 1000), 'TeffMed': k(round(n['teff_q'][1], -2)),
              'AspecMed': f2(n['A_spec_q'][1]), 'AastroLo': f1(n['absA_astro_q'][0]), 'AastroMed': f2(n['absA_astro_q'][1]),
              'AastroHi': f1(n['absA_astro_q'][2]),
              'MEBsLo': f1(n['M_EB_sin3i_q'][0]), 'MEBsMed': f1(n['M_EB_sin3i_q'][1]), 'MEBsHi': f1(n['M_EB_sin3i_q'][2]),
              'MthrsLo': f1(n['M3_sin3i_q'][0]), 'MthrsMed': f1(n['M3_sin3i_q'][1]), 'MthrsHi': f1(n['M3_sin3i_q'][2]),
              'MEBtLo': f1(n['M_EB_true_q'][0]), 'MEBtMed': f1(n['M_EB_true_q'][1]), 'MEBtHi': f1(n['M_EB_true_q'][2]),
              'MthrtLo': f1(n['M3_true_q'][0]), 'MthrtMed': f1(n['M3_true_q'][1]), 'MthrtHi': f1(n['M3_true_q'][2]),
              'MfaintMed': f2(n['Mtot_faintpair_q'][1]), 'aEBLo': f1(n['a_EB_q'][0]), 'aEBHi': f1(n['a_EB_q'][2]),
              'fEBLo': f"{n['f_EB_q'][0]:.3f}", 'fEBMed': f"{n['f_EB_q'][1]:.3f}", 'fEBHi': f2(n['f_EB_q'][2]),
              'compactID': str(n['compact']['source_id']), 'compactP': f"{n['compact']['P_out']:.0f}",
              'hdMEB': f1(nt['5307540956005282560']['M_EB_sin3i'] / np.sin(np.radians(nt['5307540956005282560']['i_out'])) ** 3)})
    for kind, tag in (('Orbital', 'O'), ('AstroSpectroSB1', 'S')):
        x = inc[kind]
        m.update({f'incCtrlN{tag}': k(x['control_n']), f'incCtrlMed{tag}': f"{x['control_raw_median']:.2f}",
                  f'incCtrlLow{tag}': pct(x['control_raw_low']), f'incPairN{tag}': k(x['n']), f'incPairMed{tag}': f"{x['median']:.2f}",
                  f'incPairLow{tag}': pct(x['low']), f'incPairLowlo{tag}': pct(x['low_ci'][0]), f'incPairLowhi{tag}': pct(x['low_ci'][1]),
                  f'incMatchMed{tag}': f"{x['m_median']:.2f}", f'incMatchLow{tag}': pct(x['m_low']), f'incExcess{tag}': pct(x['excess']),
                  f'incD{tag}': f"{x['D']:.2f}", f'incDlo{tag}': f"{x['D_ci'][0]:.2f}", f'incDhi{tag}': f"{x['D_ci'][1]:.2f}"})
    br = inc['Orbital']['by_ratio']
    for lab, key_ in (('a', '5-300'), ('b', '300-1000'), ('c', '1000-1000000000.0')):
        m[f'ratLow{lab}'] = pct(br[key_]['low']); m[f'ratN{lab}'] = k(br[key_]['n']); m[f'ratMatch{lab}'] = pct(br[key_]['m_low'])
    bs = inc['Orbital']['by_significance']
    m.update({'sigLow': pct(bs['low']['low']), 'sigLowM': pct(bs['low']['m_low']), 'sigHigh': pct(bs['high']['low']),
              'sigTop': pct(bs['top']['low']), 'sigTopM': pct(bs['top']['m_low'])})
    bpd = dr['by_predicted_delay']
    m.update({'detdelaylo': pct1(bpd['0-4']), 'detdelayhi': pct1(bpd['16-1000.0'])})
    bd = inc['Orbital']['by_depth']
    for lab in ('shallow', 'medium', 'deep'):
        m[f'dep{lab}'] = pct(bd[lab]['low']); m[f'depm{lab}'] = pct(bd[lab]['m_low'])
    de = inc['Orbital']['detections']
    m.update({'detLow': pct(de['low']), 'detExpLow': pct(de['expected_low']), 'detMed': f"{de['median']:.2f}",
              'detExpMed': f"{de['expected_median']:.2f}", 'detN': k(de['n']),
              'detKS': f"{int(np.floor(np.log10(max(de['ks_p_vs_expected'], 1e-300))))}"})
    if 'variables' in inc:
        for lab, name in (('Ecl', 'eclipsing'), ('Ell', 'ellipsoidal'), ('Lpv', 'long-period'), ('Yso', 'young stellar objects'),
                          ('Puls', 'pulsating'), ('Rot', 'rotational and active')):
            v = inc['variables'].get(name)
            m[f'var{lab}N'] = k(v['n']) if v else '--'
            m[f'var{lab}Low'] = pct(v['low']) if v else '--'
            m[f'var{lab}Match'] = pct(v['m_low']) if v else '--'
    (HERE / 'numbers.tex').write_text('% written by stats.py\n' + ''.join(f'\\newcommand{{\\{a}}}{{{b}}}\n' for a, b in m.items()))


if __name__ == '__main__':
    main()
