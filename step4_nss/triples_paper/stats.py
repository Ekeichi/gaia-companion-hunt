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

    # false-alarm test (same as triples.null, kept here with the rows for the figure)
    cc = c.set_index('source_id')
    series = {s: pd.read_csv(T.OUT / 'timing' / f'{s}.csv').dropna() for s in fit.source_id}
    nulls, null_rows = {}, []
    for f in (0.25, 0.75):
        rows = []
        for s, tm in series.items():
            r = cc.loc[s].copy()
            r['t_periastron'] += f * r.period
            if len(tm) >= 4:
                rows.append(dict(source_id=s, solution_type=r.solution_type, n_chunks=len(tm), **T.ltte_fit(tm, r)))
        g = T.graded(pd.DataFrame(rows), cc, f)
        gs = g.solution_type.isin(SPEC)
        nulls[str(f)] = {'strong_spec': int(gs.sum()), 'strong_astro': int((~gs).sum()),
                         'AB_spec': int((gs & g.grade.isin(['A', 'B'])).sum()), 'AB_astro': int((~gs & g.grade.isin(['A', 'B'])).sum()),
                         'A_spec': int((gs & (g.grade == 'A')).sum()), 'A_astro': int((~gs & (g.grade == 'A')).sum())}
        null_rows.append(g.assign(shift=f))
    n['null'] = nulls
    pd.concat(null_rows).to_csv(HERE / 'null_detections.csv', index=False)
    mean = lambda k: np.mean([nulls[s][k] for s in nulls])  # noqa: E731
    n['fa_A'] = round((mean('A_spec') + mean('A_astro')) / (n['grades']['A_spec'] + n['grades']['A_astro']), 3)
    n['fa_AB'] = round((mean('AB_spec') + mean('AB_astro')) / n['AB'], 3)
    n['fa_AB_count'] = round(mean('AB_spec') + mean('AB_astro'), 1)

    public(cat, c)
    n['inclination'] = inclination(c, cat)
    json.dump(n, open(HERE / 'numbers.json', 'w'), indent=1, default=int)
    tables(ab)
    print(json.dumps(n, indent=1, default=int))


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
        'f_EB': cat.f_EB.round(4), 'known_multiple': cat.known_triple, 'oba_teff': cat.oba})
    for k in T.CATS:
        p[f'in_{k}'] = cat[k]
    p.sort_values(['grade', 'gaia_dr4_source_id']).to_csv(HERE / 'triples_catalog.csv', index=False)


def inclination(c, cat):
    """|cos i| of the Gaia outer orbit: all DR4 orbits of a type without an eclipsing pairing (control), the eclipsing
    pairings, and the graded detections. The eclipsing inner orbit is near 90 deg, so aligned systems sit near 0.
    Writes incl_cos.csv for the figure."""
    from scipy import stats
    o = T.orbits()
    out, rows = {}, []
    for kind in ('Orbital', 'OrbitalAlternative', 'AstroSpectroSB1'):
        a = o[(o.solution_type == kind) & o.inclination.notna()]
        ctrl = np.abs(np.cos(np.radians(a[~a.source_id.isin(c.source_id)].inclination.values)))
        cc = c[c.solution_type == kind].set_index('source_id')
        pair = np.abs(np.cos(np.radians(cc.inclination.dropna().values)))
        conf = cat[cat.grade.isin(['A', 'B']) & (cat.solution_type == kind)].source_id
        cf = np.abs(np.cos(np.radians(cc.loc[conf, 'inclination'].dropna().values)))
        out[kind] = {k: {'n': len(v), 'median': round(float(np.median(v)), 3), 'frac_lt_0.1': round(float((v < 0.1).mean()), 3),
                         'ks_p_vs_control': float(stats.ks_2samp(v, ctrl).pvalue) if k != 'control' else None}
                     for k, v in (('control', ctrl), ('pairings', pair), ('detections', cf))}
        for k, v in (('control', ctrl[::50]), ('pairings', pair), ('detections', cf)):   # control thinned for the file
            rows.append(pd.DataFrame({'kind': kind, 'set': k, 'abs_cos_i': np.round(v, 4)}))
    pd.concat(rows).to_csv(HERE / 'incl_cos.csv', index=False)
    return out


def tables(ab):
    """Table 2: every spectroscopic outer orbit; Table 3: the first astrometric grade-A rows (full table online)."""
    name = lambda s: f'{s}'  # noqa: E731
    sp = ab[ab.solution_type.isin(SPEC)].sort_values('P_out')
    lines = []
    for r in sp.itertuples():
        known = r'$\star$' if r.known_triple else ''
        g = f'{r.phot_g_mean_mag:.1f}' if np.isfinite(r.phot_g_mean_mag) else '--'
        lines.append(f'{name(r.source_id)}{known} & {g} & {r.P_in:.4f} & {r.P_out:.0f} & {r.e_out:.2f} & '
                     f'${r.A:.3f}\\pm{r.sA:.3f}$ & {r.M_EB_sin3i:.2f} & {r.M1_sin3i:.2f} & {r.groups} & {r.grade} \\\\')
    (HERE / 'table_spec.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')  # \bottomrule cannot follow \input
    ast = ab[~ab.solution_type.isin(SPEC) & (ab.grade == 'A')].sort_values('dq', ascending=False).head(20)
    lines = []
    for r in ast.itertuples():
        known = r'$\star$' if r.known_triple else ''
        g = f'{r.phot_g_mean_mag:.1f}' if np.isfinite(r.phot_g_mean_mag) else '--'
        lines.append(f'{name(r.source_id)}{known} & {g} & {r.P_in:.4f} & {r.P_out:.0f} & {r.e_out:.2f} & '
                     f'${abs(r.A):.3f}\\pm{r.sA:.3f}$ & {r.a_EB_au:.2f} & {r.f_EB:.3f} & {r.groups} \\\\')
    (HERE / 'table_astro.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')


if __name__ == '__main__':
    main()
