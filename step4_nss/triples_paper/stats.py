#!/usr/bin/env python3
"""Every number quoted in the paper, from the pipeline outputs -> numbers.json, plus the LaTeX tables.
Run after `triples.py select`, `run` and `catalog`."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import triples as T  # noqa: E402

SPEC = ['AstroSpectroSB1', 'SB1']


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


def m3_for(f, m_eb=2.5):
    """Tertiary mass solving M3^3 = f (M_EB + M3)^2."""
    x = np.ones_like(f)
    for _ in range(80):
        x = (f * (m_eb + x) ** 2) ** (1 / 3)
    return x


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
    n['xmatch_AB'] = {k: int((ab[k] == True).sum()) for k in T.CATS}  # noqa: E712
    n['xmatch_AB_tess_union'] = int(((ab.Prsa22 == True) | (ab.Kostov25 == True)).sum())  # noqa: E712
    n['known_AB'] = int(ab.known_triple.sum())
    new = ab[~ab.known_triple]
    n['new_AB'] = len(new)
    n['new_A'] = int((new.grade == 'A').sum())
    n['new_B'] = int((new.grade == 'B').sum())
    n['new_spec'] = int(new.solution_type.isin(SPEC).sum())
    n['new_oba'] = int(new.oba.sum())
    n['new_noteff'] = int((new.teff_gspphot.isna() & new.teff_esphs.isna()).sum())
    n['AB_no_dr3'] = int(ab.phot_g_mean_mag.isna().sum())

    o = pd.read_csv(T.OUT / 'candidates.csv').set_index('source_id').loc[ab.source_id]
    ab['P_out'], ab['e_out'] = o.period.values, o.eccentricity.values
    ab['delay_min'] = ab.A.abs() * o.ltte_min.values
    q = lambda s, p=(10, 50, 90): [round(float(np.nanpercentile(s, x)), 3) for x in p]  # noqa: E731
    n['P_in_q'] = q(ab.P_in)
    n['P_out_q'] = q(ab.P_out)
    n['ratio_q'] = q(ab.P_out / ab.P_in)
    n['e_out_q'] = q(ab.e_out)
    n['delay_q'] = q(ab.delay_min)
    n['G_q'] = q(ab.phot_g_mean_mag)
    n['dist_pc_q'] = q(1000 / ab.parallax_dr3)
    n['teff_q'] = q(ab.teff_gspphot.fillna(ab.teff_esphs))
    n['MG_astro_q'] = q((ab.phot_g_mean_mag + 5 * np.log10(ab.parallax_dr3 / 100))[~abs_])
    n['groups'] = ab.groups.value_counts().sort_index().to_dict()
    n['A_spec_q'] = q(ab.A[abs_])
    n['A_spec_neg'] = int((ab.A[abs_] < 0).sum())
    n['absA_astro_q'] = q(ab.A[~abs_].abs())
    n['A_astro_neg'] = int((ab.A[~abs_] < 0).sum())
    n['M_EB_sin3i_q'] = q(ab.M_EB_sin3i[abs_])
    n['M1_sin3i_q'] = q(ab.M1_sin3i[abs_])
    n['a_EB_q'] = q(ab.a_EB_au[~abs_])
    n['f_EB_q'] = q(ab.f_EB[~abs_])
    n['M3_25_q'] = q(m3_for(ab.f_EB[~abs_].values))
    # combined astrometric-spectroscopic orbits carry the inclination: masses without sin i
    asp = (ab.solution_type == 'AstroSpectroSB1').values
    s3 = np.sin(np.radians(o.inclination.values)) ** 3
    n['n_astrospectro_AB'] = int(asp.sum())
    n['M_EB_true_q'] = q((ab.M_EB_sin3i.values / s3)[asp])
    n['M3_true_q'] = q((ab.M1_sin3i.values / s3)[asp])
    keep = ['grade', 'solution_type', 'P_in', 'P_out', 'e_out', 'A', 'sA', 'M_EB_sin3i', 'M1_sin3i', 'groups', 'phot_g_mean_mag',
            'parallax_dr3', 'teff_gspphot', 'known_triple']
    n['notable'] = {str(s): ab.set_index('source_id').loc[s, keep].to_dict()
                    for s in (3186122738649706240, 5307540956005282560, 6148808535395675648) if s in set(ab.source_id)}
    # if the eclipsing pair were the faint component: M_tot = a0^3/P^2 (1+|A|)^3, far too small for these stars
    a0 = o.semi_major_axis.values / o.parallax.values
    mt_faint = a0 ** 3 / (o.period.values / 365.25) ** 2 * (1 + ab.A.abs().values) ** 3
    n['Mtot_faintpair_q'] = q(mt_faint[~abs_.values])

    cc = c.set_index('source_id')
    series = {s: tm for s in fit.source_id if len(tm := pd.read_csv(T.OUT / 'timing' / f'{s}.csv').dropna()) >= 4}
    n.update(null_tests(series, cc, n))
    n['sampling'] = sampling(series)
    n['injection'] = injection(series, cc)
    n['czavalinga'] = czavalinga(res, c, cat)
    n['prior_variant'] = prior_variant(series, cc)

    public(cat, c)
    # every fitted pairing, detection or not, for reuse (no claim attached)
    allfit = fit.merge(c[['source_id', 'ra', 'dec', 'period', 'eccentricity']], on='source_id', how='left')
    allfit[['source_id', 'ra', 'dec', 'solution_type', 'P_in', 'period', 'eccentricity', 'ltte_min', 'n_chunks', 'span_d', 'A', 'sA',
            'chi2_lin', 'chi2_quad', 'chi2_ltte', 'dof']].rename(columns={'source_id': 'gaia_dr4_source_id', 'period': 'P_out',
                                                                          'eccentricity': 'e_out', 'ltte_min': 'predicted_ltte_min'}).round(5).to_csv(
        HERE / 'ltte_all_fits.csv', index=False)
    n['completeness_limits'] = completeness_limits(series, cc)
    n['inclination'] = inclination(c, cat)
    json.dump(n, open(HERE / 'numbers.json', 'w'), indent=1, default=int)
    tables(ab)
    latex(n)
    print(json.dumps(n, indent=1, default=int))


def null_tests(series, cc, n):
    """False alarms: the true timing series refitted with the Gaia orbit shifted by a fraction of a period (never near 0
    or 0.5, which give back the orbit or its mirror), and with the orbit of another system of the same kind."""
    trials, rows_all = {}, []
    rng = np.random.default_rng(7)
    orbits = [('shift', f, cc) for f in (0.2, 0.25, 0.3, 0.7, 0.75, 0.8)]
    for k in range(5):
        sw = cc.copy()
        for kind in (SPEC, ['Orbital', 'OrbitalAlternative']):
            ids = [s for s in series if cc.loc[s].solution_type in kind]
            sw.loc[ids] = cc.loc[rng.permutation(ids)].values
        orbits.append(('swap', k, sw))
    for kind, f, oc in orbits:
        shift = f if kind == 'shift' else 0.0
        rows = []
        for s, tm in series.items():
            r = oc.loc[s].copy()
            r['t_periastron'] += shift * r.period
            rows.append(dict(source_id=s, solution_type=cc.loc[s].solution_type, n_chunks=len(tm), **T.ltte_fit(tm, r)))
        g = T.graded(pd.DataFrame(rows), oc, shift)
        gs, ab = g.solution_type.isin(SPEC), g.grade.isin(['A', 'B'])
        trials[f'{kind}_{f}'] = {'AB_spec': int((gs & ab).sum()), 'AB_astro': int((~gs & ab).sum()), 'A': int((g.grade == 'A').sum()),
                                 'AB_robust': int((ab & g.robust).sum()), 'A_robust': int(((g.grade == 'A') & g.robust).sum())}
        rows_all.append(g[ab].assign(trial=f'{kind}_{f}'))
    pd.concat(rows_all).to_csv(HERE / 'null_detections.csv', index=False)
    ab_tot = np.array([t['AB_spec'] + t['AB_astro'] for t in trials.values()])
    a_tot = np.array([t['A'] for t in trials.values()])
    nA = n['grades']['A_spec'] + n['grades']['A_astro']
    rob = np.array([t['AB_robust'] for t in trials.values()]); rob_a = np.array([t['A_robust'] for t in trials.values()])
    return {'fa_robust_count': round(float(rob.mean()), 1), 'fa_robust': round(float(rob.mean()) / n['AB_robust'], 3),
            'fa_robust_A_count': round(float(rob_a.mean()), 1), 'fa_robust_A': round(float(rob_a.mean()) / n['A_robust'], 3),
            'null': trials, 'null_n_trials': len(trials),
            'fa_AB_count': round(float(ab_tot.mean()), 1), 'fa_AB_count_sd': round(float(ab_tot.std(ddof=1)), 1),
            'fa_AB': round(float(ab_tot.mean()) / n['AB'], 3), 'fa_A_count': round(float(a_tot.mean()), 1),
            'fa_A': round(float(a_tot.mean()) / nA, 3),
            'fa_spec_AB_count': round(float(np.mean([t['AB_spec'] for t in trials.values()])), 1)}


def sampling(series):
    """How many fitted series have enough epoch groups to qualify for grades B (3) and A (4)."""
    g = np.array([1 + int((np.diff(np.sort(tm.t.values)) > 150).sum()) for tm in series.values()])
    return {'n': len(g), 'ge3': int((g >= 3).sum()), 'ge4': int((g >= 4).sum())}


def injection(series, cc):
    """Completeness: a light-travel signal of typical amplitude added to the residuals of the full model of every series
    (so that no real signal remains), then the same detection and grading."""
    out = {}
    for label, a_sp, a_as in (('typical', -0.76, 1.16), ('small', -0.5, 0.8)):
        rows, inj = [], {}
        for s, tm in series.items():
            r = cc.loc[s]
            t, y, w = tm.t.values, tm.dt.values, 1 / tm.err.values ** 2
            X = np.c_[np.ones_like(t), t - t.mean(), T.z_days(t, r)]
            p = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
            a = a_sp if r.solution_type in SPEC else a_as
            inj[s] = tm.assign(dt=y - X @ p + a * T.z_days(t, r))
            rows.append(dict(source_id=s, solution_type=r.solution_type, n_chunks=len(tm), **T.ltte_fit(inj[s], r)))
        d = pd.DataFrame(rows)
        g = T.graded(d, cc, series=inj)
        g = g[g.grade.isin(['A', 'B'])]
        sp, gs = d.solution_type.isin(SPEC), g.solution_type.isin(SPEC)
        out[label] = {'A_spec': a_sp, 'absA_astro': a_as, 'spec': round(float(gs.sum() / sp.sum()), 3),
                      'astro': round(float((~gs).sum() / (~sp).sum()), 3), 'all': round(len(g) / len(d), 3),
                      'robust': round(float(g.robust.sum()) / len(d), 3)}
    return out


def completeness_limits(series, cc):
    """What stops an injected typical signal from being detected: pass rate of each criterion, and the median reduced
    chi2 of the timing residuals about the full model (scatter in excess of the formal errors)."""
    rows = []
    for s, tm in series.items():
        r = cc.loc[s]
        t, y, w = tm.t.values, tm.dt.values, 1 / tm.err.values ** 2
        X = np.c_[np.ones_like(t), t - t.mean(), T.z_days(t, r)]
        p = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
        a = -0.76 if r.solution_type in SPEC else 1.16
        f = T.ltte_fit(tm.assign(dt=y - X @ p + a * T.z_days(t, r)), r)
        rows.append(dict(Asig=abs(f['A']) / f['sA'], dq=f['chi2_quad'] - f['chi2_ltte'], red=f['chi2_ltte'] / max(f['dof'], 1),
                         groups=1 + int((np.diff(np.sort(t)) > 150).sum()), n=len(tm)))
    d = pd.DataFrame(rows)
    return {'pass_Asig': round(float((d.Asig > 5).mean()), 2), 'pass_dq': round(float((d.dq > 25).mean()), 2),
            'pass_red': round(float((d.red < 5).mean()), 2), 'pass_groups3': round(float((d.groups >= 3).mean()), 2),
            'pass_n5': round(float((d.n >= 5).mean()), 2), 'median_red_residuals': round(float(d.red.median()), 1)}


def czavalinga(res, c, cat):
    """The Gaia DR3 candidates of Czavalinga et al. (2023, VizieR J/A+A/670/A75): how many enter our test, and the outcome."""
    f = HERE / 'czavalinga2023_ids.txt'
    if not f.exists():
        import subprocess
        txt = subprocess.run(['curl', '-s', '-m', '120', 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/A%2BA/670/A75/table1'
                              '&-out=GaiaDR3&-out.max=2000'], capture_output=True, text=True).stdout
        f.write_text('\n'.join(x.strip() for x in txt.splitlines() if x.strip().isdigit() and len(x.strip()) > 6) + '\n')
    ids = {int(x) for x in f.read_text().split()}
    fitted = {s for s in ids if res.get(s, {}).get('A') is not None}
    ab = set(cat[cat.grade.isin(['A', 'B'])].source_id)
    return {'n': len(ids), 'paired': len(ids & set(c.source_id)), 'tested': len(ids & set(res)), 'fitted': len(fitted),
            'AB': len(fitted & ab), 'strong': len(fitted & set(cat.source_id))}


def prior_variant(series, cc):
    """Variant: period, periastron time, eccentricity and argument of periastron free within their Gaia errors (Gaussian
    priors), with the true orbit and with the orbit shifted by 1/4 and 3/4 period. Cached: about 10 min."""
    f = HERE / 'prior_variant.json'
    if f.exists():
        return json.load(open(f))
    from scipy.optimize import least_squares
    import pyarrow.dataset as ds
    cols = ['source_id', 'solution_type', 'period_error', 't_periastron_error', 'eccentricity_error', 'arg_periastron_error']
    er = ds.dataset(T.NSS / 'NssTwoBodyOrbit', format='parquet').to_table(columns=cols).to_pandas()
    er = er[er.solution_type.isin(T.OUTER)].drop_duplicates('source_id').set_index('source_id')

    def z(t, P, tp, e, w, a):
        r = pd.Series(dict(period=P, t_periastron=tp, eccentricity=e, arg_periastron=w, a1sini_au=a))
        return T.z_days(t, r)

    def fit(tm, r, e_, shift):
        t, y, s = tm.t.values, tm.dt.values, tm.err.values
        g0 = np.array([r.period, r.t_periastron + shift * r.period, r.eccentricity, r.arg_periastron])
        sg = np.array([e_.period_error, e_.t_periastron_error, e_.eccentricity_error, e_.arg_periastron_error], float)
        sg = np.where(np.isfinite(sg) & (sg > 0), sg, [1e-6 * r.period, 1e-3, 1e-4, 1e-2])   # no error given: held fixed

        def resid(p):
            P, tp, e, w = g0 + p[3:] * sg
            m = p[0] + p[1] * (t - t.mean()) + p[2] * z(t, P, tp, np.clip(e, 0, 0.95), w, r.a1sini_au)
            return np.r_[(y - m) / s, p[3:]]
        X = np.c_[np.ones_like(t), t - t.mean(), z(t, *g0, r.a1sini_au)]
        p0 = np.r_[np.linalg.lstsq(X / s[:, None], y / s, rcond=None)[0], np.zeros(4)]
        sol = least_squares(resid, p0, method='lm')
        chi = float(np.sum(sol.fun ** 2))
        C = np.linalg.pinv(sol.jac.T @ sol.jac)
        sA = float(np.sqrt(C[2, 2] * max(1.0, float(np.sum(sol.fun[:len(t)] ** 2)) / max(len(t) - 3, 1))))
        return sol.x[2], sA, chi

    out = {}
    for shift in (0.0, 0.25, 0.75):
        rows = []
        for s, tm in series.items():
            if s not in er.index:
                continue
            r = cc.loc[s]
            A, sA, chi = fit(tm, r, er.loc[s], shift)
            q = T.ltte_fit(tm, r)
            rows.append(dict(source_id=s, solution_type=r.solution_type, n_chunks=len(tm), A=A, sA=sA, chi2_ltte=chi,
                             chi2_quad=q['chi2_quad'], chi2_lin=q['chi2_lin'], dof=len(tm) - 3))
        g = T.graded(pd.DataFrame(rows), cc, shift)
        out[str(shift)] = int(g.grade.isin(['A', 'B']).sum())
    json.dump(out, open(f, 'w'))
    return out


def public(cat, c):
    """The machine-readable catalogue (all 475 timing detections, with their grade) -> triples_catalog.csv."""
    o = c.set_index('source_id').loc[cat.source_id]
    tic = [(T.OUT / 'lc' / str(s) / 'done').read_text().strip() for s in cat.source_id]
    p = pd.DataFrame({
        'gaia_dr4_source_id': cat.source_id, 'tic': [int(x) for x in tic], 'ra': cat.ra.round(6), 'dec': cat.dec.round(6),
        'G_dr3': cat.phot_g_mean_mag.round(3), 'teff_dr3': cat.teff_gspphot.fillna(cat.teff_esphs).round(0),
        'outer_solution': cat.solution_type, 'P_in_d': cat.P_in.round(6), 'P_out_d': o.period.values.round(3),
        'e_out': o.eccentricity.values.round(3), 'i_out_deg': o.inclination.values.round(1),
        'A': cat.A.round(4), 'sigma_A': cat.sA.round(4), 'n_times': cat.n_chunks, 'epoch_groups': cat.groups,
        'phase_coverage': cat.cover, 'chi2_lin': cat.chi2_lin.round(2), 'chi2_quad': cat.chi2_quad.round(2),
        'chi2_ltte': cat.chi2_ltte.round(2), 'dof': cat.dof, 'grade': cat.grade,
        'M_EB_sin3i': cat.M_EB_sin3i.round(3), 'M3_sin3i': cat.M1_sin3i.round(3), 'a_EB_au': cat.a_EB_au.round(3),
        'f_EB': cat.f_EB.round(4), 'jk_min_sig': cat.jk_min_sig.round(2), 'jk_max_dev': cat.jk_max_dev.round(2), 'robust': cat.robust,
        'known_multiple': cat.known_triple, 'oba_teff': cat.oba})
    for k in T.CATS:
        p[f'in_{k}'] = cat[k]
    p.sort_values(['grade', 'gaia_dr4_source_id']).to_csv(HERE / 'triples_catalog.csv', index=False)


def inclination(c, cat):
    """|cos i| of the Gaia outer orbit for all DR4 orbits of a type without an eclipsing pairing (control), the eclipsing
    pairings and the graded detections; the control reweighted to the pairings in period, significance, parallax and
    eccentricity; and a mixture of the matched control with aligned orbits (mutual inclination ~ Rayleigh(sigma), eclipsing
    inner orbit, random nodes, each pairing's inclination error). Writes incl_cos.csv for the figure."""
    from scipy import optimize, stats
    import pyarrow.dataset as ds
    cols = ['source_id', 'solution_type', 'period', 'significance', 'parallax', 'eccentricity', 'inclination', 'inclination_error']
    o = ds.dataset(T.NSS / 'NssTwoBodyOrbit', format='parquet').to_table(columns=cols).to_pandas()
    rng = np.random.default_rng(1)
    out, rows = {}, []
    bins = np.linspace(0, 1, 21)

    def key(d):
        f = lambda x, w: np.floor(x / w).astype(int).astype(str)  # noqa: E731
        return (f(np.log10(d.period), 0.1) + '_' + f(np.log10(d.significance), 0.1) + '_' + f(np.log10(d.parallax), 0.15)
                + '_' + f(d.eccentricity, 0.1))

    for kind in ('Orbital', 'OrbitalAlternative', 'AstroSpectroSB1'):
        a = o[(o.solution_type == kind) & o.inclination.notna()].drop_duplicates('source_id')
        pair_d = a[a.source_id.isin(c[c.solution_type == kind].source_id)]
        ctrl_d = a[~a.source_id.isin(c.source_id)]
        cosv = lambda d: np.abs(np.cos(np.radians(d.inclination.values)))  # noqa: E731
        ctrl, pair = cosv(ctrl_d), cosv(pair_d)
        conf = cat[cat.grade.isin(['A', 'B']) & (cat.solution_type == kind)].source_id
        cf = cosv(a[a.source_id.isin(conf)])
        res = {k: {'n': len(v), 'median': round(float(np.median(v)), 3), 'frac_lt_0.1': round(float((v < 0.1).mean()), 3),
                   'ks_p_vs_control': float(stats.ks_2samp(v, ctrl).pvalue) if k != 'control' else None}
               for k, v in (('control', ctrl), ('pairings', pair), ('detections', cf))}
        for k, v in (('control', ctrl[::50]), ('pairings', pair), ('detections', cf)):   # control thinned for the file
            rows.append(pd.DataFrame({'kind': kind, 'set': k, 'abs_cos_i': np.round(v, 4)}))
        if kind != 'OrbitalAlternative':
            ok_p = (pair_d.parallax > 0) & (pair_d.significance > 0)
            ok_c = (ctrl_d.parallax > 0) & (ctrl_d.significance > 0)
            kp, kc = key(pair_d[ok_p]), key(ctrl_d[ok_c])
            w = kc.map(kp.value_counts() / kc.value_counts()).fillna(0).values
            xc, xp = ctrl[ok_c.values], pair[ok_p.values]
            samp = rng.choice(xc[w > 0], 200000, p=w[w > 0] / w[w > 0].sum())
            hc = np.histogram(samp, bins, density=True)[0] / 20
            hp = np.histogram(xp, bins)[0]
            ierr = pair_d.inclination_error.fillna(pair_d.inclination_error.median()).values
            N = 200000
            r2 = np.random.default_rng(2)
            u_ci, u_sg, u_ph, u_dO, u_e = (r2.uniform(0, 0.15, N) * r2.choice([-1, 1], N), r2.uniform(size=N),
                                           r2.uniform(size=N), r2.uniform(0, 2 * np.pi, N), r2.choice(ierr, N) * r2.standard_normal(N))

            def aligned(sig):
                ii, phi = np.arccos(u_ci), np.radians(sig) * np.sqrt(-2 * np.log(u_ph))
                co = np.cos(ii) * np.cos(phi) + np.sin(ii) * np.sin(phi) * np.cos(u_dO)
                io = np.degrees(np.arccos(np.clip(co, -1, 1))) + u_e
                return np.histogram(np.abs(np.cos(np.radians(io))), bins, density=True)[0] / 20

            def nll(p, h):
                if not (0 <= p[0] <= 1 and 0.5 <= p[1] <= 60):
                    return 1e12
                return -np.sum(h * np.log(np.maximum((1 - p[0]) * hc + p[0] * aligned(p[1]), 1e-12)))
            best = min((optimize.minimize(nll, [f0, s0], args=(hp,), method='Nelder-Mead') for f0 in (0.2, 0.5) for s0 in (5, 15, 30)),
                       key=lambda r: r.fun)
            boot = np.array([optimize.minimize(nll, best.x, args=(np.histogram(rng.choice(xp, len(xp)), bins)[0],),
                                               method='Nelder-Mead').x for _ in range(40)])
            srt = np.argsort(samp)
            res['matched_control'] = {'median': round(float(np.median(samp)), 3), 'frac_lt_0.1': round(float((samp < 0.1).mean()), 3),
                                      'ks_p_pairings': float(stats.ks_2samp(xp, samp).pvalue), 'bins_covered': round(float(kp.isin(kc).mean()), 3)}
            res['mixture'] = {'f_aligned': round(float(best.x[0]), 3), 'f_aligned_sd': round(float(boot[:, 0].std()), 3),
                              'sigma_deg': round(float(best.x[1]), 1), 'sigma_deg_sd': round(float(boot[:, 1].std()), 1),
                              'median_inclination_error_deg': round(float(np.median(ierr)), 1)}
            del srt
        out[kind] = res
    pd.concat(rows).to_csv(HERE / 'incl_cos.csv', index=False)
    return out


def latex(n):
    """numbers.tex: one macro per number quoted in the text, and the tables of the sample and of the false-alarm trials."""
    def k(x):                                     # 16741 -> 16\,741
        x = int(round(x))
        return f'{x:,}'.replace(',', '\\,')
    pct = lambda x: f'{100 * x:.0f}'  # noqa: E731
    pct1 = lambda x: f'{100 * x:.1f}'  # noqa: E731
    g, t, cz, inj, cl, inc = n['grades'], n['tess'], n['czavalinga'], n['injection'], n['completeness_limits'], n['inclination']
    few = t['few_chunks'] + t['no_usable_chunk'] + t['crash']
    # detections beyond the false alarms, per fitted system, over the completeness for a typical signal
    frac_triple = (n['AB'] - n['fa_AB_count']) / (n['fitted_spec'] + n['fitted_astro']) / inj['typical']['all']
    pv = n['prior_variant']
    m = {
        'Ncand': k(n['candidates']), 'NnssEB': k(n['cand_route']['nss_eb']), 'Nvari': k(n['cand_route']['vari_eb']),
        'NOrb': k(n['cand_outer']['Orbital']), 'NOrbAlt': k(n['cand_outer']['OrbitalAlternative']),
        'NSBone': k(n['cand_outer']['SB1']), 'NASB': k(n['cand_outer']['AstroSpectroSB1']),
        'Ntested': k(n['tested']), 'Ntestedspec': k(n['tested_spec']), 'Ntestedastro': k(n['tested_astro']),
        'Nnolc': k(t['no_lc']), 'Nfew': k(few), 'Ncrash': k(t['crash']),
        'Nfit': k(n['fitted_spec'] + n['fitted_astro']), 'Nfitspec': k(n['fitted_spec']), 'Nfitastro': k(n['fitted_astro']),
        'medchunks': k(n['fit_chunks_median']), 'medspan': k(round(n['fit_span_median_d'], -1)),
        'Ngethree': k(n['sampling']['ge3']), 'Ngefour': k(n['sampling']['ge4']),
        'Nstrong': k(n['strong']), 'NA': k(g['A_spec'] + g['A_astro']), 'NAspec': k(g['A_spec']), 'NAastro': k(g['A_astro']),
        'NB': k(g['B_spec'] + g['B_astro']), 'NBspec': k(g['B_spec']), 'NBastro': k(g['B_astro']),
        'NC': k(g['C_spec'] + g['C_astro']), 'NCspec': k(g['C_spec']), 'NCastro': k(g['C_astro']),
        'NAB': k(n['AB']), 'NABspec': k(n['AB_spec']), 'NABastro': k(n['AB_astro']),
        'Nrobust': k(n['AB_robust']), 'NArobust': k(n['A_robust']), 'Ndevfail': k(n['AB_dev_fail']),
        'Ntrials': k(n['null_n_trials']), 'faAB': f"{n['fa_AB_count']:.0f}", 'faABsd': f"{n['fa_AB_count_sd']:.0f}",
        'faABpct': pct(n['fa_AB']), 'faA': f"{n['fa_A_count']:.0f}", 'faApct': pct(n['fa_A']),
        'faRob': f"{n['fa_robust_count']:.0f}", 'faRobpct': pct(n['fa_robust']), 'faRobA': f"{n['fa_robust_A_count']:.0f}",
        'faRobApct': pct(n['fa_robust_A']), 'faSpec': f"{n['fa_spec_AB_count']:.0f}",
        'Nprior': k(pv['0.0']), 'Npriornull': k((pv['0.25'] + pv['0.75']) / 2), 'priorpct': pct((pv['0.25'] + pv['0.75']) / 2 / pv['0.0']),
        'compl': pct1(inj['typical']['all']), 'complsmall': pct1(inj['small']['all']), 'complrob': pct1(inj['typical']['robust']),
        'medredres': f"{cl['median_red_residuals']:.0f}", 'passAsig': pct(cl['pass_Asig']), 'passdq': pct(cl['pass_dq']),
        'passred': pct(cl['pass_red']), 'passgroups': pct(cl['pass_groups3']), 'fractriple': pct(min(frac_triple, 1)),
        'Czn': k(cz['n']), 'Czpaired': k(cz['paired']), 'Cztested': k(cz['tested']), 'Czfit': k(cz['fitted']), 'CzAB': k(cz['AB']),
        'Czpct': pct(cz['AB'] / cz['fitted']),
        'Nknown': k(n['known_AB']), 'Nnew': k(n['new_AB']), 'NnewA': k(n['new_A']), 'NnewB': k(n['new_B']),
        'Nnewspec': k(n['new_spec']), 'Nnewoba': k(n['new_oba']), 'NVSX': k(n['xmatch_AB']['VSX']),
        'NTESScat': k(n['xmatch_AB_tess_union']), 'NMSC': k(n['xmatch_AB']['MSC']), 'NCz': k(n['xmatch_AB']['Czavalinga23']),
        'NSBnine': k(n['xmatch_AB']['SB9']), 'NWDS': k(n['xmatch_AB']['WDS']), 'NBork': k(n['xmatch_AB']['Borkovits16']),
        'detrate': pct1((n['AB'] - n['fa_AB_count']) / (n['fitted_spec'] + n['fitted_astro'])),
        'NASBab': k(n['n_astrospectro_AB']), 'NAneg': k(n['A_astro_neg']), 'NApos': k(n['AB_astro'] - n['A_astro_neg']),
    }
    for kind, tag in (('Orbital', 'O'), ('AstroSpectroSB1', 'S')):
        q = inc[kind]
        m[f'incCtrlN{tag}'] = k(q['control']['n']); m[f'incCtrlMed{tag}'] = f"{q['control']['median']:.2f}"
        m[f'incCtrlLow{tag}'] = pct(q['control']['frac_lt_0.1']); m[f'incPairN{tag}'] = k(q['pairings']['n'])
        m[f'incPairMed{tag}'] = f"{q['pairings']['median']:.2f}"; m[f'incPairLow{tag}'] = pct(q['pairings']['frac_lt_0.1'])
        m[f'incKS{tag}'] = f"{int(np.floor(np.log10(q['pairings']['ks_p_vs_control'])))}"
        m[f'incMatchMed{tag}'] = f"{q['matched_control']['median']:.2f}"
        m[f'incMatchKS{tag}'] = f"{int(np.floor(np.log10(q['matched_control']['ks_p_pairings'])))}"
        m[f'incDetN{tag}'] = k(q['detections']['n']); m[f'incDetMed{tag}'] = f"{q['detections']['median']:.2f}"
        mx = q['mixture']
        m[f'mixF{tag}'] = pct(mx['f_aligned']); m[f'mixFsd{tag}'] = pct(mx['f_aligned_sd'])
        m[f'mixSig{tag}'] = f"{mx['sigma_deg']:.0f}"; m[f'mixSigsd{tag}'] = f"{max(mx['sigma_deg_sd'], 1):.0f}"
        m[f'incErr{tag}'] = f"{mx['median_inclination_error_deg']:.1f}"
    (HERE / 'numbers.tex').write_text('% written by stats.py\n' + ''.join(f'\\newcommand{{\\{a}}}{{{b}}}\n' for a, b in m.items()))
    # the false-alarm trials
    rows = []
    for name, tr in n['null'].items():
        kind, f = name.split('_')
        lab = f'orbit shifted by {float(f):.2f}\\,$P_{{\\rm out}}$' if kind == 'shift' else f'orbits exchanged (draw {int(f) + 1})'
        rows.append(f"{lab} & {tr['AB_spec']} & {tr['AB_astro']} & {tr['A']} & {tr['AB_robust']} \\\\")
    rows.append('\\midrule')
    rows.append(f"mean of {n['null_n_trials']} trials & {n['fa_spec_AB_count']:.1f} & {n['fa_AB_count'] - n['fa_spec_AB_count']:.1f} & "
                f"{n['fa_A_count']:.1f} & {n['fa_robust_count']:.1f} \\\\")
    rows.append(f"true orbits & {n['AB_spec']} & {n['AB_astro']} & {g['A_spec'] + g['A_astro']} & {n['AB_robust']} \\\\")
    (HERE / 'table_null.tex').write_text('\n'.join(rows) + '\n\\bottomrule\n')


def tables(ab):
    """Table 2: every spectroscopic outer orbit; Table 3: the first astrometric grade-A rows (full table online)."""
    name = lambda s: f'{s}'  # noqa: E731
    sp = ab[ab.solution_type.isin(SPEC)].sort_values('P_out')
    lines = []
    for r in sp.itertuples():
        known = (r'$\star$' if r.known_triple else '') + (r'$^\dagger$' if r.robust else '')
        g = f'{r.phot_g_mean_mag:.1f}' if np.isfinite(r.phot_g_mean_mag) else '--'
        lines.append(f'{name(r.source_id)}{known} & {g} & {r.P_in:.4f} & {r.P_out:.0f} & {r.e_out:.2f} & '
                     f'${r.A:.3f}\\pm{r.sA:.3f}$ & {r.M_EB_sin3i:.2f} & {r.M1_sin3i:.2f} & {r.groups} & {r.grade} \\\\')
    (HERE / 'table_spec.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')  # \bottomrule cannot follow \input
    ast = ab[~ab.solution_type.isin(SPEC) & (ab.grade == 'A')].sort_values('dq', ascending=False).head(20)
    lines = []
    for r in ast.itertuples():
        known = (r'$\star$' if r.known_triple else '') + (r'$^\dagger$' if r.robust else '')
        g = f'{r.phot_g_mean_mag:.1f}' if np.isfinite(r.phot_g_mean_mag) else '--'
        lines.append(f'{name(r.source_id)}{known} & {g} & {r.P_in:.4f} & {r.P_out:.0f} & {r.e_out:.2f} & '
                     f'${abs(r.A):.3f}\\pm{r.sA:.3f}$ & {r.a_EB_au:.2f} & {r.f_EB:.3f} & {r.groups} \\\\')
    (HERE / 'table_astro.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')


if __name__ == '__main__':
    main()
