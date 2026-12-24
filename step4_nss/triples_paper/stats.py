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


DR4P = ('SELECT source_id, phot_g_mean_mag, parallax FROM gaiadr4.gaia_source WHERE source_id IN ({})')


def load():
    """Candidates, fit results and catalogue, with DR4 G magnitude and parallax (Gaia archive, cached)."""
    c = pd.read_csv(T.OUT / 'candidates.csv')
    res = {}
    for line in open(T.OUT / 'ltte.jsonl'):
        r = json.loads(line)
        res[r['source_id']] = r
    cat = pd.read_csv(T.OUT / 'catalog.csv')                          # written by triples.py catalog
    cat = cat.merge(pd.read_csv(HERE / 'prior_art.csv').drop(columns='tic').rename(columns={'gaia_dr4_source_id': 'source_id'}),
                    on='source_id', how='left', validate='1:1')       # written by prior_art.py
    cat['known_triple'] |= cat.MSC2026 | cat.Mitnyan24 | cat.Borkovits26
    cat['dr4_timing'] = cat.Badul26 | cat.Roberts26 | cat.Islam26 | cat.Taubenheim26 | cat.Skydex.notna()
    cat['first_report'] = ~(cat.known_triple | cat.dr4_timing | cat.Doos26 | cat.SIMBAD_hint.notna())
    cat.to_csv(HERE.parent / 'triples_results' / 'catalog.csv', index=False)   # released copy, read by figs.py
    f = HERE.parent / 'triples_results' / 'dr4_params.csv'
    if not f.exists():
        T.tap_async(DR4P.format(','.join(map(str, cat.source_id))), f)
    d4 = pd.read_csv(f).rename(columns={'phot_g_mean_mag': 'G_dr4', 'parallax': 'parallax_dr4'})
    return c, res, cat.merge(d4, on='source_id', how='left')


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
def gaia_errors(cc):
    """Uncertainties of the outer orbit actually paired with each eclipsing binary (same source, solution type and period;
    a source can have several NSS solutions, e.g. a short spectroscopic orbit of the inner pair)."""
    import pyarrow.dataset as ds
    cols = ['source_id', 'solution_type', 'period', 'period_error', 't_periastron_error', 'eccentricity_error', 'arg_periastron_error']
    er = ds.dataset(T.NSS / 'NssTwoBodyOrbit', format='parquet').to_table(columns=cols).to_pandas()
    er = er[er.solution_type.isin(T.OUTER) & er.source_id.isin(cc.index)]
    m = er.merge(cc[['solution_type', 'period']].rename(columns={'period': 'P_c'}).reset_index(), on=['source_id', 'solution_type'])
    m = m.loc[(m.period - m.P_c).abs().groupby(m.source_id).idxmin()]
    return m.set_index('source_id')


def null_tests(series, cc, n, ab_ids):
    """False alarms: every timing series refitted with a wrong orbit, six phase shifts (0.2-0.8 of the period) and five
    exchanges with another system of the same kind (no system keeps its own). Same detection, grading and jackknife."""
    trials, rows_all = {}, []
    orbits = [('shift', f, cc, {s: s for s in series}) for f in (0.2, 0.25, 0.3, 0.7, 0.75, 0.8)]
    for k in range(5):
        sw, owner = cc.copy(), {}
        for kind in (SPEC, ['Orbital', 'OrbitalAlternative']):
            ids = [s for s in series if cc.loc[s].solution_type in kind]
            perm = derange(ids)
            sw.loc[ids] = cc.loc[perm].values
            owner.update(zip(ids, perm))
        orbits.append(('swap', k, sw, owner))
    for kind, f, oc, owner in orbits:
        shift = f if kind == 'shift' else 0.0
        rows = []
        for s, tm in series.items():
            r = oc.loc[s].copy()
            r['t_periastron'] += shift * r.period
            rows.append(dict(source_id=s, solution_type=cc.loc[s].solution_type, n_chunks=len(tm), **T.ltte_fit(tm, r)))
        g = T.graded(pd.DataFrame(rows), oc, shift)
        g = g[g.grade.isin(['A', 'B'])].assign(trial=f'{kind}_{f}', on_detection=lambda x: x.source_id.isin(ab_ids),
                                               orbit_of=lambda x: x.source_id.map(owner), shift=shift)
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
    out['fa_by_type'] = {k: round(mean(nr.solution_type.isin(sel)), 2) for k, sel in
                         (('SB1', ['SB1']), ('AstroSpectroSB1', ['AstroSpectroSB1']), ('astrometric', ['Orbital', 'OrbitalAlternative']))}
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


def fap(items, series, cc, n_orbits=1000, n_max=10000):
    """Orbit-specificity of each detection: the fraction of random wrong orbits (half phase shifts uniform in 0.15-0.4 and
    0.6-0.85 of the period, half complete orbits of other systems of the same kind) with which its timing series still
    passes the detection criteria and the amplitude cut. items: (source_id, orbit row actually tested). Fractions near
    the 0.01 threshold of the validated tier (0.003-0.02) are refined in blocks of n_orbits up to n_max orbits; each
    (source, orbit) pair has its own random stream, so the result does not depend on the order of the calculation."""
    kinds = {k: [s for s in series if cc.loc[s].solution_type in sel] for k, sel in (('spec', SPEC), ('astro', ['Orbital', 'OrbitalAlternative']))}
    out = []
    for s, r0 in items:
        tm, rng = series[s], np.random.default_rng([int(s), int(round(r0.period * 1e3)), int(round(abs(r0.t_periastron) * 1e3))])
        pool = [x for x in kinds['spec' if cc.loc[s].solution_type in SPEC else 'astro'] if x != s]
        hits = n = 0
        while n < n_orbits or (n < n_max and 0.003 <= hits / n < 0.02):
            for k in range(n_orbits):
                if k % 2 == 0:
                    r = r0.copy()
                    u = rng.uniform(0.15, 0.65)
                    r['t_periastron'] += (u if u < 0.4 else u + 0.2) * r.period
                else:
                    r = cc.loc[pool[rng.integers(len(pool))]]
                hits += passes(T.ltte_fit(tm, r), r)
            n += n_orbits
        out.append(hits / n)
    return out


def rank_test(series, cc, ab_ids, n_shift=19):
    """Population test with no detection threshold: for each fitted series with at least five points, rank the
    improvement chi2_lin - chi2_LTTE of the true Gaia orbit among n_shift phase-shifted copies (0.15-0.4 and 0.6-0.85 of
    the period, avoiding the mirror orbit at 0.5). Because the shifts avoid windows around the true phase and its mirror,
    and chi2 varies smoothly with phase, the chance rate exceeds 1/(n_shift+1); it is measured by ranking each series with
    the orbit of an unrelated system. The excess over it bounds from below the fraction carrying the predicted curve."""
    def rank(tm, r0):
        f0 = T.ltte_fit(tm, r0)
        d0 = f0['chi2_lin'] - f0['chi2_ltte']
        better = 0
        for _ in range(n_shift):
            r = r0.copy()
            u = RNG.uniform(0.15, 0.65)
            r['t_periastron'] += (u if u < 0.4 else u + 0.2) * r.period
            f = T.ltte_fit(tm, r)
            better += (f['chi2_lin'] - f['chi2_ltte']) >= d0
        return better
    ids = [s for s, tm in series.items() if len(tm) >= 5]
    other = {}
    for kind in (SPEC, ['Orbital', 'OrbitalAlternative']):        # empirical null: the same ranking with an unrelated orbit
        k_ids = [s for s in ids if cc.loc[s].solution_type in kind]
        other.update(zip(k_ids, derange(k_ids)))
    rows = []
    for s in ids:
        b, b0 = rank(series[s], cc.loc[s]), rank(series[s], cc.loc[other[s]])
        rows.append(dict(source_id=s, solution_type=cc.loc[s].solution_type, top=b == 0, rank=b, top_null=b0 == 0, det=s in ab_ids))
    d = pd.DataFrame(rows)
    p0 = float(d.top_null.mean())                                 # compare with 1/(n_shift+1) for independent ranks
    def bound(x):
        p = x.top.mean()
        err = np.hypot(np.sqrt(p * (1 - p) / len(x)), np.sqrt(p0 * (1 - p0) / len(d))) / (1 - p0)
        return {'n': len(x), 'p_top': round(float(p), 3), 'p_top_err': round(float(np.sqrt(p * (1 - p) / len(x))), 3),
                'frac_lower': round(float((p - p0) / (1 - p0)), 3), 'frac_err': round(float(err), 3),
                'n_lower': int(round((p - p0) / (1 - p0) * len(x)))}
    out = {'p0_empirical': round(p0, 3), 'p0_nominal': round(1 / (n_shift + 1), 3),
           'all': bound(d), 'non_detections': bound(d[~d.det]), 'detections': bound(d[d.det]),
           'det_rank_ge5': int((d[d.det]['rank'] >= 5).sum()), 'n_shift': n_shift}
    for k, sel in (('SB1', ['SB1']), ('AstroSpectroSB1', ['AstroSpectroSB1']), ('astrometric', ['Orbital', 'OrbitalAlternative'])):
        out[k] = bound(d[d.solution_type.isin(sel)])
    d.to_csv(HERE / 'rank_test.csv', index=False)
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
    for label, a_sp, a_as, rescale in (('typical', -0.76, 1.16, True), ('small', -0.51, 0.78, True), ('half', -0.38, 0.58, True),
                                        ('unscaled', -0.76, 1.16, False)):
        rec = []
        for k in range(n_real):
            rows, inj = [], {}
            for s, tm in series.items():
                r = cc.loc[s]
                tm = tm.sort_values('t')
                t, y, w = tm.t.values, tm.dt.values, 1 / tm.err.values ** 2
                z = T.zchunk(tm, r)
                X = np.c_[np.ones_like(t), t - t.mean(), z]
                p = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
                a = a_sp if r.solution_type in SPEC else a_as
                grp = np.r_[0, np.cumsum(np.diff(t) > 150)]          # one random sign per epoch group (wild cluster bootstrap)
                shrink = np.sqrt(len(t) / max(len(t) - 3, 1)) if rescale else 1.0   # residuals of a 3-parameter fit are shrunk
                inj[s] = tm.assign(dt=(y - X @ p) * shrink * RNG.choice([-1, 1], grp[-1] + 1)[grp] + a * z)
                rows.append(dict(source_id=s, solution_type=r.solution_type, n_chunks=len(tm), **T.ltte_fit(inj[s], r)))
            d = pd.DataFrame(rows)
            g = T.graded(d, cc, series=inj)
            g = g[g.grade.isin(['A', 'B'])]
            d['rec'] = d.source_id.isin(g.source_id)
            d['elig'] = d.chi2_ltte / d.dof.clip(lower=1) < 5
            d['rob'] = d.source_id.isin(g[g.robust].source_id)
            rec.append(d.assign(real=k))
        d = pd.concat(rec)
        if label == 'typical':                         # per-system recovery, for the inclination selection function
            d.groupby('source_id').rec.mean().reset_index().to_csv(HERE / 'injection_rows.csv', index=False)
        d['delay'] = [abs(a_sp if cc.loc[s].solution_type in SPEC else a_as) * cc.loc[s].ltte_min for s in d.source_id]
        o = {'A_spec': a_sp, 'absA_astro': a_as, 'all': round(float(d.rec.mean()), 3), 'robust': round(float(d.rob.mean()), 3),
             'all_sd': round(float(d.groupby('real').rec.mean().std(ddof=1)), 4),
             'eligible': round(float(d.elig.mean()), 3), 'efficiency': round(float(d[d.elig].rec.mean()), 3)}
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
    zz = z.set_index('source_id')
    mis = [s for s, rt in zip(hit, ratio) if abs(rt - 1) >= 0.1]
    val = set(cat[cat.validated].source_id)
    return {'n': len(ids), 'paired': len(ids & set(c.source_id)), 'tested': len(ids & set(res)), 'fitted': len(fitted),
            'AB': len(hit), 'P_ratio_dr4_dr3_q': q(ratio), 'P_within_10pct': int(np.sum(np.abs(np.array(ratio) - 1) < 0.1)),
            'mismatch_n': len(mis), 'mismatch_Pdr4_range': [round(float(min(cc.loc[mis].period)), 0), round(float(max(cc.loc[mis].period)), 0)] if mis else None,
            'mismatch_Pdr3_range': [round(float(min(zz.loc[mis].P_out_dr3)), 0), round(float(max(zz.loc[mis].P_out_dr3)), 0)] if mis else None,
            'mismatch_validated': len(set(mis) & val), 'mismatch_ratio_range': [round(float(min(rt for s_, rt in zip(hit, ratio) if s_ in mis)), 2),
                                                                round(float(max(rt for s_, rt in zip(hit, ratio) if s_ in mis)), 2)] if mis else None}


def external(cat, cc, series):
    """Independent eclipse-timing outer orbits: the Kepler light-travel solutions of Borkovits et al. (2016, B16) for
    catalogue systems, with uncertainties, the offset of the time of periastron in phase, and an out-of-sample test: the
    delay curve predicted over the Kepler mission (BJD 2454964-2456424) from the fixed DR4 orbit and the TESS amplitude,
    compared with the B16 solution, whose delay carries a leading minus sign (their Eq. for Delta_LTTE): fitted as alpha x
    (B16 curve) + linear ephemeris (alpha = +1 for agreement) and with alpha fixed to +1 (a strict prediction). Also the
    TESS timing alone fitted with the outer period fixed to the B16 value and to the Gaia value, all other elements free.
    Plus the eclipse-timing period of Gies et al. (2015) for KIC 4848423. Cached VizieR queries."""
    f = HERE / 'external_validation.csv'
    if f.exists():
        return pd.read_csv(f)
    from scipy.optimize import least_squares

    def get(url):
        t = subprocess.run(['curl', '-s', '-m', '60', url], capture_output=True, text=True).stdout
        return [x.split('\t') for x in t.splitlines() if x and not x.startswith('#') and x.strip() and not x.startswith('-')]
    er = gaia_errors(cc)
    ab = cat[cat.grade.isin(['A', 'B'])]
    rows = []
    for r in ab[ab.Borkovits16 == True].itertuples():  # noqa: E712
        kic = [x[0].strip() for x in get(f'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/MNRAS/455/4136/table2'
                                         f'&-c={r.ra}+{r.dec}&-c.rs=5&-out=KIC') if x[0].strip().isdigit()]
        for tab, cover in (('table3', '>2'), ('table4', '1-2'), ('table5', '<1')):
            for x in get(f'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/MNRAS/455/4136/{tab}&KIC={kic[0]}'
                         '&-out=KIC,P2,e_P2,asin(i2),e_asin(i2),e2,e_e2,omega2,e_omega2,tau2,e_tau2'):
                if x[0].strip() == kic[0]:
                    v = [float(y) if y.strip() else np.nan for y in x[1:]]
                    rows.append(dict(source_id=r.source_id, name=f'KIC {kic[0]}', ref='B16', cycles=cover, P_lit=v[0], P_lit_err=v[1],
                                     asini_lit_rsun=v[2], asini_lit_err=v[3], e_lit=v[4], e_lit_err=v[5], w_lit=v[6], w_lit_err=v[7],
                                     tau_lit=v[8] + 2400000, tau_lit_err=v[9]))
    rows.append(dict(source_id=2076286902851413376, name='KIC 4848423', ref='G15', cycles='', P_lit=2.81 * 365.25))   # Gies et al. 2015
    d = pd.DataFrame(rows)
    A = ab.set_index('source_id').A

    def b16(t, P, e, w, tau, asini_au):
        M = 2 * np.pi * (t - tau) / P
        E = M.copy()
        for _ in range(50):
            E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
        return -asini_au * T.LTD * (1 - e ** 2) / (1 + e * np.cos(nu)) * np.sin(nu + np.radians(w))

    def tess_chi2(tm, o, P):
        """TESS timing alone with the outer period fixed to P; amplitude, eccentricity (<0.9), argument and time of
        periastron free, plus the linear ephemeris (best of several starting phases)."""
        t, y, sg = tm.t.values, tm.dt.values, tm.err.values
        best = np.inf
        for ph in np.linspace(0, 1, 8, endpoint=False):
            for w0 in (0.0, 90.0, 180.0, 270.0):
                def res(p):
                    rr = o.copy()
                    rr['period'], rr['t_periastron'], rr['eccentricity'], rr['arg_periastron'] = P, p[1], np.clip(p[2], 0, 0.9), p[3]
                    m = p[4] + p[5] * (t - t.mean()) + p[0] * T.zchunk(tm, rr)
                    return (y - m) / sg
                p0 = [abs(A[o.name]) if o.name in A.index else 1.0, o.t_periastron + ph * P, max(o.eccentricity, 0.05), w0, 0.0, 0.0]
                try:
                    best = min(best, float(np.sum(least_squares(res, p0, method='trf', max_nfev=400).fun ** 2)))
                except Exception:
                    pass
        return best
    out = []
    for r in d.itertuples():
        o, e = cc.loc[r.source_id].copy(), er.loc[r.source_id]
        o.name = r.source_id
        row = r._asdict()
        row.update(P_out_gaia=o.period, P_err=e.period_error, e_gaia=o.eccentricity, e_err=e.eccentricity_error, w_gaia=o.arg_periastron,
                   asini_ours_rsun=abs(A[r.source_id]) * o.a1sini_au * 215.032)
        if np.isfinite(getattr(r, 'tau_lit', np.nan)):
            tp = T.GAIA_T0 + 2457000 + o.t_periastron
            row['dphase'] = ((tp - r.tau_lit) / o.period + 0.5) % 1 - 0.5
            row['dphase_err'] = np.sqrt(e.t_periastron_error ** 2 + ((tp - r.tau_lit) * e.period_error / o.period) ** 2
                                        + r.tau_lit_err ** 2) / o.period
            t = np.linspace(2454964.5, 2456424.0, 400) - 2457000
            ours = A[r.source_id] * T.z_days(t, o)
            kep = b16(t + 2457000, r.P_lit, r.e_lit, r.w_lit, r.tau_lit, r.asini_lit_rsun / 215.032)
            amp = np.ptp(kep) / 2
            X = np.c_[kep, np.ones_like(t), t - t.mean()]
            p, *_ = np.linalg.lstsq(X, ours, rcond=None)
            row['alpha'] = p[0]
            row['resid_frac'] = np.std(ours - X @ p) / amp
            q, *_ = np.linalg.lstsq(X[:, 1:], ours - kep, rcond=None)               # alpha fixed to +1
            row['resid_fixed'] = np.std(ours - kep - X[:, 1:] @ q) / amp
        tm = series[r.source_id]
        row['chi2_tess_Plit'] = tess_chi2(tm, o, r.P_lit)
        row['chi2_tess_Pgaia'] = tess_chi2(tm, o, o.period)
        row['n_tess'] = len(tm)
        out.append(row)
    d = pd.DataFrame(out).drop(columns=['Index'])
    d.to_csv(f, index=False)
    return d


def prior_variant(series, cc):
    """Variant: period, periastron time, eccentricity and argument of periastron free within their Gaia errors (Gaussian
    priors), with the true orbit and the orbit shifted by 1/4 and 3/4 period. Cached (about 10 min)."""
    f = HERE / 'prior_variant.json'
    if f.exists():
        return json.load(open(f))
    from scipy.optimize import least_squares
    er = gaia_errors(cc)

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
    er = gaia_errors(cc)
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


VAR_SQL = ("SELECT n.source_id, n.period, n.significance, n.parallax, n.eccentricity, n.inclination, n.inclination_error, "
           "c.classifier_best_class_name, c.classifier_best_class_prob FROM gaiadr4.nss_two_body_orbit AS n "
           "JOIN gaiadr4.vari_classifier_result AS c ON c.source_id = n.source_id "
           "WHERE n.solution_type = 'Orbital' AND c.classifier_best_class_prob > 0.5")
AMP_SQL = ("SELECT v.source_id, v.trimmed_range_mag_g_fov, v.std_dev_mag_g_fov FROM gaiadr4.vari_summary AS v "
           "JOIN gaiadr4.nss_two_body_orbit AS n ON n.source_id = v.source_id WHERE n.solution_type = 'Orbital'")


def simbad_check(cat):
    """SIMBAD bibliography of the catalogue systems (asynchronous SIMBAD TAP job, cached in triples_results/simbad_refs.csv):
    papers whose title mentions a third body, light-travel time, eclipse timing or period changes, for manual review."""
    f = HERE.parent / 'triples_results' / 'simbad_refs.csv'
    if not f.exists():
        return None
    r = pd.read_csv(f)
    r['source_id'] = r.id.str.replace('Gaia DR3 ', '', regex=False).astype('int64')
    ab = cat[cat.grade.isin(['A', 'B'])]
    r = r[r.source_id.isin(ab.source_id)]
    pat = r'(?i)tripl|third|tertiar|light.?travel|LTTE|LITE|timing|O-C|O−C|period (change|variation)|apsidal|multiple'
    hit = r[r.title.fillna('').str.contains(pat)]
    hit.to_csv(HERE / 'simbad_flagged.csv', index=False)
    per = r.dropna(subset=['bibcode']).groupby('source_id').bibcode.nunique()
    return {'n_in_simbad': int(r.source_id.nunique()), 'n_with_refs': int((per > 0).sum()), 'refs_median': float(per.median()),
            'n_flagged_systems': int(hit.source_id.nunique()), 'n_flagged_papers': int(hit.bibcode.nunique())}


def var_queries():
    """Orbital solutions of classified DR4 variables, and the G-band variability amplitude of all variables with an
    Orbital solution (asynchronous Gaia archive jobs, cached in data/nss/triples)."""
    for q_, f in ((VAR_SQL, T.OUT / 'var_orbits.csv'), (AMP_SQL, T.OUT / 'var_amplitude.csv')):
        if not f.exists():
            T.tap_async(q_, f)


def inclination(c, cat, res):
    """Edge-on excess of outer orbits around eclipsing binaries: control = all DR4 orbits of the type without an
    eclipsing pairing, reweighted to the pairings in period, significance, parallax and eccentricity. Effect sizes with
    bootstrap intervals; dependence on period ratio and eclipse depth; the timing detections against the matched
    control weighted by the injection completeness at each inclination; and DR4 variables that do not eclipse."""
    from scipy import stats
    import pyarrow.dataset as ds
    cols = ['source_id', 'solution_type', 'period', 'significance', 'parallax', 'eccentricity', 'inclination', 'inclination_error',
            'semi_major_axis', 'semi_amplitude_primary']
    o = T.with_delay(ds.dataset(T.NSS / 'NssTwoBodyOrbit', format='parquet').to_table(columns=cols).to_pandas())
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
            cut = ctrl[ctrl.ltte_min.between(2, 60)]           # same 2-60 min cut as the tested pairings: a0 sin i / parallax
            kc, xc = key(cut), cosv(cut)
            kd = key(det)
            wd = kc.map(kd.value_counts() / kc.value_counts()).fillna(0).values      # control matched to the detections
            inj = pd.read_csv(HERE / 'injection_rows.csv')
            inj = inj.merge(pair[['source_id', 'inclination']], on='source_id')
            bins = np.linspace(0, 1, 11)
            comp = np.array([inj[(np.abs(np.cos(np.radians(inj.inclination))) >= lo) & (np.abs(np.cos(np.radians(inj.inclination))) < hi)].rec.mean()
                             for lo, hi in zip(bins[:-1], bins[1:])])
            md = RNG.choice(xc[wd > 0], 200000, p=wd[wd > 0] / wd[wd > 0].sum())
            mw = RNG.choice(md, 200000, p=(lambda wt: wt / wt.sum())(comp[np.minimum((md * 10).astype(int), 9)]))
            xd = cosv(det)
            from scipy.stats import binomtest
            dv = det[det.source_id.isin(cat[cat.validated].source_id)]
            kv = key(dv)
            wv = kc.map(kv.value_counts() / kc.value_counts()).fillna(0).values
            mv0 = RNG.choice(xc[wv > 0], 200000, p=wv[wv > 0] / wv[wv > 0].sum())
            mv = RNG.choice(mv0, 200000, p=(lambda wt: wt / wt.sum())(comp[np.minimum((mv0 * 10).astype(int), 9)]))
            xv = cosv(dv)
            res_k['detections_validated'] = {'n': len(xv), 'k': int((xv < 0.1).sum()), 'low': round(float(np.mean(xv < 0.1)), 3),
                                             'expected_low': round(float(np.mean(mv < 0.1)), 3),
                                             'binom_p': float(binomtest(int((xv < 0.1).sum()), len(xv), float(np.mean(mv < 0.1)),
                                                                        alternative='greater').pvalue)}
            pin_med = pair.P_in.median()
            res_k['pin_split'] = {f'{lo}-{hi}': [round(float(np.mean(cosv(pair[(pair.period >= lo) & (pair.period < hi) & sel]) < 0.1)), 3)
                                                 for sel in (pair.P_in < pin_med, pair.P_in >= pin_med)]
                                  for lo, hi in ((0, 200), (200, 400), (400, 800), (800, 1600), (1600, 1e5))}
            res_k['detections'] = {'n': len(xd), 'median': round(float(np.median(xd)), 3), 'low': round(float(np.mean(xd < 0.1)), 3),
                                   'binom_p': float(binomtest(int((xd < 0.1).sum()), len(xd), float(np.mean(mw < 0.1)), alternative='greater').pvalue),
                                   'expected_median': round(float(np.median(mw)), 3), 'expected_low': round(float(np.mean(mw < 0.1)), 3),
                                   'ks_p_vs_expected': float(stats.ks_2samp(xd, mw).pvalue), 'completeness_by_cos': [round(float(v), 3) for v in comp]}
        out[kind] = res_k
    # DR4 variables that do not eclipse (Gaia vari_classifier_result x Orbital solutions, queried by var_tap.py)
    f = T.OUT / 'var_orbits.csv'                 # written by var_queries()
    if f.exists():
        v = pd.read_csv(f)
        v = v[v.inclination.notna() & (v.parallax > 0) & (v.significance > 0) & ~v.source_id.isin(c.source_id)].drop_duplicates('source_id')
        a = o[(o.solution_type == 'Orbital') & o.inclination.notna() & (o.parallax > 0) & (o.significance > 0)].drop_duplicates('source_id')
        ctrl = a[~a.source_id.isin(c.source_id) & ~a.source_id.isin(v.source_id)]
        kc, xc = key(ctrl), cosv(ctrl)
        groups = {'ellipsoidal': ['ELL'], 'long-period': ['LPV'], 'young stellar objects': ['YSO'],
                  'pulsating': ['DSCT|SXPHE', 'SPB', 'BCEP', 'GDOR', 'CEP', 'RR'], 'rotational and active': ['SOLARLIKE', 'RS']}
        cls = v.classifier_best_class_name.str.upper()
        out['variables'] = {name: summary(cosv(v[cls.isin(lab)]), kc, xc, v[cls.isin(lab)])[0]
                            for name, lab in groups.items() if cls.isin(lab).sum() >= 50}
        out['variables_classes'] = cls.value_counts().head(25).to_dict()
    # amplitude-matched: non-eclipsing variables against our pairings in bins of Gaia G-band variability amplitude
    fa = T.OUT / 'var_amplitude.csv'
    if f.exists() and fa.exists():
        amp = pd.read_csv(fa).drop_duplicates('source_id').set_index('source_id').trimmed_range_mag_g_fov
        a = o[(o.solution_type == 'Orbital') & o.inclination.notna()].drop_duplicates('source_id')
        pair = a[a.source_id.isin(c[c.solution_type == 'Orbital'].source_id)]
        ne = v[~v.classifier_best_class_name.str.upper().isin(['ECL', 'ELL'])]
        pa, na = amp.reindex(pair.source_id).values, amp.reindex(ne.source_id).values
        xp, xn = cosv(pair), cosv(ne)

        def frac(x):
            b = [np.mean(RNG.choice(x, len(x)) < 0.1) for _ in range(300)] if len(x) else [np.nan]
            return {'n': len(x), 'low': round(float(np.mean(x < 0.1)), 3) if len(x) else None,
                    'low_ci': [round(float(q_), 3) for q_ in np.percentile(b, [2.5, 97.5])]}
        out['amplitude'] = {f'{lo}-{hi}': {'pairings': frac(xp[(pa >= lo) & (pa < hi)]), 'nonecl': frac(xn[(na >= lo) & (na < hi)])}
                            for lo, hi in ((0.05, 0.2), (0.2, 0.5), (0.5, 50))}
        bins = np.r_[0, np.logspace(-2.5, 0.7, 25), 50]
        hp = np.histogram(pa[np.isfinite(pa)], bins)[0] / np.isfinite(pa).sum()
        hn = np.histogram(na[np.isfinite(na)], bins)[0]
        ix = np.clip(np.digitize(na, bins) - 1, 0, len(hp) - 1)
        w = np.where(np.isfinite(na), hp[ix] / np.maximum(hn[ix], 1), 0)
        out['amplitude']['reweighted_nonecl_low'] = round(float(np.sum(w * (xn < 0.1)) / w.sum()), 3)
        out['amplitude']['pairings_below_05'] = round(float(np.mean(pa < 0.5)), 2)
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
    n['edge_dropped_chunks'] = int(sum(res[s].get('n_edge', 0) for s in fit.source_id))          # fitted systems only
    n['edge_systems'] = int(sum(res[s].get('n_edge', 0) > 0 for s in fit.source_id))
    abid = set(cat[cat.grade.isin(['A', 'B'])].source_id)
    n['edge_cat_chunks'] = int(sum(res[s].get('n_edge', 0) for s in abid))
    n['edge_cat_systems'] = int(sum(res[s].get('n_edge', 0) > 0 for s in abid))
    import pyarrow.dataset as ds
    nso = ds.dataset(T.NSS / 'NssTwoBodyOrbit', format='parquet').to_table(columns=['source_id', 'solution_type']).to_pandas()
    nso = nso[nso.solution_type.isin(T.OUTER) & nso.source_id.isin(c.source_id)]
    multi = nso.groupby('source_id').solution_type.nunique() > 1
    n['multi_outer'] = int(multi.sum())                                                          # pairings with a choice of orbit type
    n['multi_AB'] = int(multi.reindex(list(abid)).fillna(False).sum())
    led = [res[s]['ltte_min'] for s in fit.source_id if res[s].get('n_edge', 0) > 0]
    lno = [res[s]['ltte_min'] for s in fit.source_id if not res[s].get('n_edge', 0) > 0]
    n['edge_ltte_median'] = [round(float(np.median(led)), 1), round(float(np.median(lno)), 1)]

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
    new = ab[ab.first_report]
    late = ab[~ab.known_triple]
    n['prior'] = {'dr4_timing': int(late.dr4_timing.sum()), 'doos_only': int((late.Doos26 & ~late.dr4_timing).sum()),
                  'hint_only': int((late.SIMBAD_hint.notna() & ~late.dr4_timing & ~late.Doos26).sum()),
                  'new_tested': int(new.Roberts26_A_ratio.notna().sum()), 'new_followup': int(new.Roberts26_followup.sum()),
                  **{k: int(ab[k].sum()) for k in ('Roberts26', 'Islam26', 'Doos26', 'Badul26')}}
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
                 ('delay_q', ab.delay_min), ('G_q', ab.G_dr4), ('dist_pc_q', 1000 / ab.parallax_dr4),
                 ('teff_q', ab.teff_gspphot.fillna(ab.teff_esphs)), ('A_spec_q', ab.A[abs_]), ('absA_astro_q', ab.A[~abs_].abs()),
                 ('M_EB_sin3i_q', ab.M_EB_sin3i[abs_]), ('M3_sin3i_q', ab.M1_sin3i[abs_]), ('a_EB_q', ab.a_EB_au[~abs_]),
                 ('f_EB_q', ab.f_EB[~abs_]), ('MG_astro_q', (ab.G_dr4 + 5 * np.log10(ab.parallax_dr4 / 100))[~abs_])):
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
    gof = [0, 0]
    for s, tm in series.items():
        if len(tm) >= 5:
            o_ = cc.loc[s].copy()
            for j, sh in enumerate((0.0, 0.25)):
                o_['t_periastron'] = cc.loc[s].t_periastron + sh * o_.period
                f_ = T.ltte_fit(tm, o_)
                gof[j] += f_['chi2_ltte'] / max(f_['dof'], 1) < 5
    n['gof_true_shift'] = [int(x) for x in gof]
    n.update(null_tests(series, cc, n, ab_ids))
    n['sampling'] = {'n': len(series), 'ge3': int(sum(1 + int((np.diff(np.sort(tm.t.values)) > 150).sum()) >= 3 for tm in series.values())),
                     'ge4': int(sum(1 + int((np.diff(np.sort(tm.t.values)) > 150).sum()) >= 4 for tm in series.values()))}
    grid = threshold_grid(series, cc, n, ab_ids)
    n['grid_rate_range'] = [float(grid.rate.min()), float(grid.rate.max())]
    n['injection'] = injection(series, cc)
    n['detection_rates'] = detection_rates(res, t, cat)
    n['prior_variant'] = prior_variant(series, cc)
    n['rank'] = rank_test(series, cc, set(cat[cat.grade.isin(['A', 'B'])].source_id))
    po = per_object(cat, cc, res)
    cat = cat.merge(po, on='source_id')
    cat['fap'] = fap([(s, cc.loc[s]) for s in cat.source_id], series, cc)
    cat['validated'] = cat.grade.isin(['A', 'B']) & cat.robust & (cat.fap < 0.01)
    n['czavalinga'] = czavalinga(res, c, cat)
    # expected false alarms in the validated tier: the null passes that are robust and themselves orbit-specific
    nr = pd.read_csv(HERE / 'null_detections.csv')
    items = []
    for r in nr.itertuples():
        o_ = cc.loc[r.orbit_of].copy()
        o_['t_periastron'] += r.shift * o_.period
        items.append((r.source_id, o_))
    nr['fap'] = fap(items, series, cc)
    nr.to_csv(HERE / 'null_detections.csv', index=False)
    n['fa_validated_count'] = round(float((nr.robust & (nr.fap < 0.01)).sum()) / n['null_n_trials'], 1)
    n['fa_validated_on_det'] = round(float((nr.robust & (nr.fap < 0.01) & nr.on_detection).sum()) / n['null_n_trials'], 1)
    cat['scaled_ok'] = (cat.dq / cat.red.clip(lower=1)) > 25
    ab = ab.merge(cat[['source_id', 'dyn_ratio', 'sigma_phase', 'fap', 'scaled_ok', 'validated']], on='source_id')
    val = ab[ab.validated]
    n.update({'val': len(val), 'val_A': int((val.grade == 'A').sum()), 'val_spec': int(val.solution_type.isin(SPEC).sum()),
              'val_new': int(val.first_report.sum()), 'supported': n['AB'] - len(val)})
    for k, d in (('all', ab), ('val', val)):                          # same Gaia orbit, independent reduction of TESS
        x = d.Roberts26_A_ratio.dropna()
        n[f'roberts_{k}'] = {'n': len(x), 'same_sign': int((x > 0).sum()), 'within_30pct': int((x.sub(1).abs() < 0.3).sum()),
                             'median': round(float(x.median()), 3)}
    n['fa_validated'] = round(n['fa_validated_count'] / max(len(val), 1), 3)
    n['fap_ge_005'] = int((ab.fap >= 0.05).sum())
    n['Alt1_fap_med'] = round(float(ab[(~ab.solution_type.isin(SPEC)) & (ab.A.abs() < 1)].fap.median()), 3)
    n['Age1_fap_med'] = round(float(ab[(~ab.solution_type.isin(SPEC)) & (ab.A.abs() >= 1)].fap.median()), 3)
    # detection rates per type, net of the false alarms of the same type
    dr = n['detection_rates']
    n['net_rates'] = {}
    for k, ks in (('SB1', ['SB1']), ('AstroSpectroSB1', ['AstroSpectroSB1']), ('astrometric', ['Orbital', 'OrbitalAlternative'])):
        det_ = sum(dr[x]['det'] for x in ks)
        nn_ = sum(dr[x]['n'] for x in ks)
        n['net_rates'][k] = round((det_ - n['fa_by_type'][k]) / nn_, 4)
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
    ext = external(cat, cc, series)
    n['simbad'] = simbad_check(cat)
    n['external'] = ext.to_dict(orient='records')
    var_queries()
    n['inclination'] = inclination(c, cat, res)
    keep = ['grade', 'solution_type', 'P_in', 'P_out', 'e_out', 'i_out', 'A', 'sA', 'M_EB_sin3i', 'M1_sin3i', 'groups',
            'G_dr4', 'parallax_dr4', 'robust', 'dyn_ratio', 'fap']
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
        'G_dr4': cat.G_dr4.round(3), 'parallax_dr4': cat.parallax_dr4.round(4),
        'teff_dr3': cat.teff_gspphot.fillna(cat.teff_esphs).round(0),
        'outer_solution': cat.solution_type, 'P_in_d': cat.P_in.round(6), 'P_out_d': o.period.values.round(3),
        'e_out': o.eccentricity.values.round(3), 'omega_out_deg': o.arg_periastron.values.round(2),
        't_periastron_bjd': (T.GAIA_T0 + 2457000 + o.t_periastron.values).round(3), 'i_out_deg': o.inclination.values.round(1),
        'predicted_ltte_min': o.ltte_min.values.round(3), 'A': cat.A.round(4), 'sigma_A': cat.sA.round(4),
        'n_times': cat.n_chunks, 'epoch_groups': cat.groups, 'phase_coverage': cat.cover, 'chi2_lin': cat.chi2_lin.round(2),
        'chi2_quad': cat.chi2_quad.round(2), 'chi2_ltte': cat.chi2_ltte.round(2), 'dof': cat.dof, 'grade': cat.grade,
        'flag_few_groups': cat.groups < 3,
        'flag_implausible_A': ~cat.plausible.astype(bool), 'validated': cat.validated,
        'jk_min_sig': cat.jk_min_sig.round(2), 'jk_max_dev': cat.jk_max_dev.round(2), 'robust': cat.robust,
        'p_wo': cat.fap.round(4), 'scaled_dchi2_ok': cat.scaled_ok, 'dyn_ratio': cat.dyn_ratio.round(3),
        'sigma_phase': cat.sigma_phase.round(3),
        'M_EB_sin3i': cat.M_EB_sin3i.round(3), 'M3_sin3i': cat.M1_sin3i.round(3), 'a_EB_au': cat.a_EB_au.round(3),
        'f_EB': cat.f_EB.round(4), 'known_multiple': cat.known_triple, 'oba_teff': cat.oba,
        'first_report': cat.first_report})
    for k in T.CATS:
        p[f'in_{k}'] = cat[k]
    for k in ('MSC2026', 'Mitnyan24', 'Borkovits26', 'Badul26', 'Roberts26', 'Islam26', 'Taubenheim26', 'Doos26', 'Skydex',
              'SIMBAD_hint', 'Roberts26_followup', 'Roberts26_A_ratio'):
        p[k] = cat[k]
    p.sort_values(['grade', 'gaia_dr4_source_id']).to_csv(HERE / 'triples_catalog.csv', index=False)
    allfit = fit.merge(cc[['ra', 'dec', 'period', 'eccentricity', 'inclination', 'arg_periastron', 't_periastron', 'a1sini_au']].reset_index(),
                       on='source_id', how='left')
    allfit['t_periastron'] = allfit.t_periastron + T.GAIA_T0 + 2457000
    allfit['fail'] = ['' if (abs(r.A) / r.sA > 5 and r.chi2_quad - r.chi2_ltte > 25 and r.chi2_ltte / max(r.dof, 1) < 5) else
                      ''.join(c_ for c_, bad in (('S', abs(r.A) / r.sA <= 5), ('Q', r.chi2_quad - r.chi2_ltte <= 25),
                                                  ('R', r.chi2_ltte / max(r.dof, 1) >= 5)) if bad) for r in allfit.itertuples()]
    allfit[['source_id', 'ra', 'dec', 'solution_type', 'P_in', 'period', 'eccentricity', 'arg_periastron', 't_periastron', 'inclination',
            'a1sini_au', 'ltte_min', 'n_chunks', 'span_d', 'A', 'sA', 'chi2_lin', 'chi2_quad', 'chi2_ltte', 'dof', 'fail']].rename(
        columns={'source_id': 'gaia_dr4_source_id', 'period': 'P_out', 'eccentricity': 'e_out', 'arg_periastron': 'omega_out_deg',
                 't_periastron': 't_periastron_bjd', 'inclination': 'i_out', 'ltte_min': 'predicted_ltte_min'}).round(6).to_csv(
        HERE / 'ltte_all_fits.csv', index=False)
    pd.concat([tm.assign(gaia_dr4_source_id=s) for s, tm in series.items()])[
        ['gaia_dr4_source_id', 't', 'dt', 'err', 'n', 't0', 't1', 'seg']].to_csv(HERE / 'timing_all.csv.gz', index=False)


def tables(ab, grid, ext, n):
    """Appendix tables: spectroscopic systems, best astrometric systems, threshold grid, external comparison, nulls."""
    sym = lambda r: ((r'$\star$' if r.known_triple else '') + (r'$^\dagger$' if r.robust else '')  # noqa: E731
                     + (r'$^\ddagger$' if r.dyn_ratio > 0.3 else ''))
    fapf = lambda v: '$<$0.001' if v < 0.001 else f'{v:.3f}'  # noqa: E731
    gfmt = lambda v: f'{v:.1f}' if np.isfinite(v) else '--'  # noqa: E731
    lines = []
    for r in ab[ab.solution_type.isin(SPEC)].sort_values('P_out').itertuples():
        if r.solution_type == 'AstroSpectroSB1':
            s3 = np.sin(np.radians(r.i_out)) ** 3
            mass = f'{r.i_out:.0f} & {r.M_EB_sin3i / s3:.2f} & {r.M1_sin3i / s3:.2f}'
        else:
            mass = f'-- & {r.M_EB_sin3i:.2f}$^s$ & {r.M1_sin3i:.2f}$^s$'
        lines.append(f'{r.source_id}{sym(r)} & {gfmt(r.G_dr4)} & {r.P_in:.4f} & {r.P_out:.0f} & {r.e_out:.2f} & '
                     f'${r.A:.3f}\\pm{r.sA:.3f}$ & {mass} & {fapf(r.fap)} & {r.grade}{"v" if r.validated else ""} \\\\')
    (HERE / 'table_spec.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')     # \bottomrule cannot follow \input
    lines = []
    kic = pd.read_csv(HERE / 'external_validation.csv').query("ref == 'B16'").set_index('source_id').name.str.replace(' ', '~')
    for r in ab[~ab.solution_type.isin(SPEC) & (ab.grade == 'A') & ab.validated].sort_values(['fap', 'dq'], ascending=[True, False]).head(20).itertuples():
        lines.append(f'{r.source_id}{sym(r)}{" (" + kic[r.source_id] + ")" if r.source_id in kic.index else ""} & {gfmt(r.G_dr4)} & {r.P_in:.4f} & {r.P_out:.0f} & {r.e_out:.2f} & '
                     f'${abs(r.A):.3f}\\pm{r.sA:.3f}$ & {r.a_EB_au:.2f} & {r.f_EB:.3f} & {fapf(r.fap)} \\\\')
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
    """Table of independent eclipse-timing outer orbits."""
    lines = []
    for r in ext.itertuples():
        full = np.isfinite(r.asini_lit_rsun) if hasattr(r, 'asini_lit_rsun') else False
        if full:
            fa = '.1f' if r.asini_lit_err < 1 else '.0f'
            fe = '.3f' if r.e_lit_err < 0.005 else '.2f'
            extra = (f' & ${r.asini_lit_rsun:{fa}}\\pm{r.asini_lit_err:{fa}}$ & {r.asini_ours_rsun:.0f} & ${r.e_lit:{fe}}\\pm{r.e_lit_err:{fe}}$ & '
                     f'${r.e_gaia:.2f}\\pm{r.e_err:.2f}$ & {r.w_lit:.0f} & {r.w_gaia:.0f} & ${r.dphase:+.2f}\\pm{r.dphase_err:.2f}$ & '
                     f'${r.alpha:+.2f}$ & {100 * r.resid_frac:.0f} & {100 * r.resid_fixed:.0f}')
        else:
            extra = ' & -- & -- & -- & -- & -- & -- & -- & -- & -- & --'
        cyc = f' ({r.cycles})' if isinstance(r.cycles, str) and r.cycles else ''
        fp = '.1f' if r.P_lit_err < 1 else '.0f'
        plit = f'${r.P_lit:{fp}}\\pm{r.P_lit_err:{fp}}$' if np.isfinite(r.P_lit_err) else f'{r.P_lit:.0f}'
        fg = '.1f' if r.P_err < 1 else '.0f'
        lines.append(f'{r.name} & {plit}{cyc} & ${r.P_out_gaia:{fg}}\\pm{r.P_err:{fg}}${extra} & {r.ref} \\\\')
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
        'NpriorDR': k(n['prior']['dr4_timing']), 'NpriorDoos': k(n['prior']['doos_only']), 'NpriorHint': k(n['prior']['hint_only']),
        'NnewT': k(n['prior']['new_tested']), 'NnewF': k(n['prior']['new_followup']),
        'Nrob': k(n['prior']['Roberts26']), 'Nisl': k(n['prior']['Islam26']), 'Ndoos': k(n['prior']['Doos26']),
        'NrobT': k(n['roberts_all']['n']), 'NrobSign': k(n['roberts_all']['same_sign']), 'NrobIn': k(n['roberts_all']['within_30pct']),
        'robMed': f"{n['roberts_all']['median']:.2f}", 'NrobVT': k(n['roberts_val']['n']), 'NrobVIn': k(n['roberts_val']['within_30pct']),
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
    rk, am, de2 = n['rank'], inc['Orbital'].get('amplitude', inc.get('amplitude', {})), inc['Orbital']['detections']
    m.update({'Nval': k(n['val']), 'NvalA': k(n['val_A']), 'Nvalspec': k(n['val_spec']), 'Nvalnew': k(n['val_new']),
              'Nsupp': k(n['supported']), 'faVal': f"{n['fa_validated_count']:.1f}", 'faValpct': pct1(n['fa_validated']),
              'faValOnDet': f"{n['fa_validated_on_det']:.1f}", 'Nfapfive': k(n['fap_ge_005']),
              'fapAltone': f"{n['Alt1_fap_med']:.3f}", 'fapAgeone': f"{n['Age1_fap_med']:.3f}",
              'rkN': k(rk['all']['n']), 'rkPzero': pct1(rk['p0_empirical']), 'rkTop': pct(rk['all']['p_top']), 'rkFrac': pct(rk['all']['frac_lower']),
              'rkNlow': k(round(rk['all']['n_lower'], -1)), 'rkNdTop': pct(rk['non_detections']['p_top']),
              'rkNdFrac': pct(rk['non_detections']['frac_lower']), 'rkNdN': k(round(rk['non_detections']['n_lower'], -1)),
              'rkDetTop': pct(rk['detections']['p_top']), 'rkDetLow': k(rk['det_rank_ge5']), 'rkShift': k(rk['n_shift']),
              'rkSBone': pct(rk['SB1']['frac_lower']), 'rkASB': pct(rk['AstroSpectroSB1']['frac_lower']), 'rkAstro': pct(rk['astrometric']['frac_lower']),
              'netSBone': pct1(n['net_rates']['SB1']), 'netASB': pct1(n['net_rates']['AstroSpectroSB1']), 'netAstro': pct1(n['net_rates']['astrometric']),
              'complhalf': pct1(inj['half']['all']), 'complunsc': pct1(inj['unscaled']['all']), 'Nedgecat': k(n['edge_cat_chunks']), 'Nedgecatsys': k(n['edge_cat_systems']),
              'Nmulti': k(n['multi_outer']), 'detBinom': f"{int(np.floor(np.log10(max(de2['binom_p'], 1e-300))))}"})
    if 'amplitude' in inc:
        a_ = inc['amplitude']
        for lab, key_ in (('a', '0.05-0.2'), ('b', '0.2-0.5'), ('c', '0.5-50')):
            m[f'ampP{lab}'] = pct(a_[key_]['pairings']['low']); m[f'ampPN{lab}'] = k(a_[key_]['pairings']['n'])
            m[f'ampN{lab}'] = pct(a_[key_]['nonecl']['low']); m[f'ampNN{lab}'] = k(a_[key_]['nonecl']['n'])
            m[f'ampNlo{lab}'] = pct(a_[key_]['nonecl']['low_ci'][0]); m[f'ampNhi{lab}'] = pct(a_[key_]['nonecl']['low_ci'][1])
            m[f'ampPlo{lab}'] = pct(a_[key_]['pairings']['low_ci'][0]); m[f'ampPhi{lab}'] = pct(a_[key_]['pairings']['low_ci'][1])
        m['ampRew'] = pct(a_['reweighted_nonecl_low']); m['ampBelow'] = pct(a_['pairings_below_05'])
    for lab, name in (('Ell', 'ellipsoidal'), ('Lpv', 'long-period'), ('Yso', 'young stellar objects'), ('Puls', 'pulsating'),
                      ('Rot', 'rotational and active')):
        v_ = inc.get('variables', {}).get(name)
        if v_:
            m[f'var{lab}lo'] = pct(v_['low_ci'][0]); m[f'var{lab}hi'] = pct(v_['low_ci'][1])
    for lab in ('a', 'b', 'c'):
        key_ = {'a': '5-300', 'b': '300-1000', 'c': '1000-1000000000.0'}[lab]
        m[f'ratLo{lab}'] = pct(inc['Orbital']['by_ratio'][key_]['low_ci'][0]); m[f'ratHi{lab}'] = pct(inc['Orbital']['by_ratio'][key_]['low_ci'][1])
    m['incLowSlo'] = pct(inc['AstroSpectroSB1']['low_ci'][0]); m['incLowShi'] = pct(inc['AstroSpectroSB1']['low_ci'][1])
    dv = inc['Orbital']['detections_validated']
    m.update({'rkFracErr': pct(rk['all']['frac_err']), 'dvN': k(dv['n']), 'dvK': k(dv['k']), 'dvLow': pct(dv['low']),
              'dvExp': pct(dv['expected_low']), 'dvBinom': f"{int(np.floor(np.log10(max(dv['binom_p'], 1e-300))))}"})
    ps = inc['Orbital']['pin_split']
    m.update({'pinLoA': pct(ps['0-200'][0]), 'pinHiA': pct(ps['0-200'][1]), 'pinLoE': pct(ps['1600-100000.0'][0]),
              'pinHiE': pct(ps['1600-100000.0'][1])})
    bd_ = inj['typical']['by_delay']
    m.update({'cdA': pct1(bd_['0-4']), 'cdB': pct1(bd_['4-8']), 'cdC': pct1(bd_['8-16']), 'cdD': pct1(bd_['16-1000.0'])})
    ratios = [n['net_rates'][k_] / inj['typical'][k2] for k_, k2 in (('SB1', 'SB1'), ('AstroSpectroSB1', 'AstroSpectroSB1'),
                                                                     ('astrometric', 'astrometric'))]
    m.update({'netratioLo': pct(min(ratios)), 'netratioHi': pct(max(ratios))})
    czn = n['czavalinga']
    m.update({'Czmis': k(czn['mismatch_n']), 'CzmisLo': k(czn['mismatch_Pdr4_range'][0]), 'CzmisHi': k(czn['mismatch_Pdr4_range'][1]),
              'Czmisval': k(czn['mismatch_validated']), 'Czmislo': f"{czn['mismatch_ratio_range'][0]:.2f}", 'Czmismax': f"{czn['mismatch_ratio_range'][1]:.2f}"})
    ex = pd.read_csv(HERE / 'external_validation.csv')
    good = ex[(ex.ref == 'B16') & (ex.cycles != '<1')]
    bad = ex[(ex.ref == 'B16') & (ex.cycles == '<1')].iloc[0]
    m.update({'exAlphaLo': f"{good.alpha.min():.2f}", 'exAlphaHi': f"{good.alpha.max():.2f}",
              'exResLo': pct(good.resid_frac.min()), 'exResHi': pct(good.resid_frac.max()),
              'exFixLo': pct(good.resid_fixed.min()), 'exFixHi': pct(good.resid_fixed.max()),
              'exPhase': f"{np.ceil(good.dphase.abs().max() * 100) / 100:.2f}", 'exAsini': pct((good.asini_ours_rsun / good.asini_lit_rsun - 1).abs().max()),
              'exEsig': f"{((good.e_gaia - good.e_lit).abs() / np.hypot(good.e_err, good.e_lit_err)).max():.1f}",
              'badPhase': f"{bad.dphase:+.2f}", 'badPhaseErr': f"{bad.dphase_err:.2f}", 'badAlpha': f"{bad.alpha:.2f}",
              'badRes': pct(bad.resid_frac), 'badFix': pct(bad.resid_fixed), 'badPlit': k(bad.P_lit), 'badPliterr': k(bad.P_lit_err),
              'badPg': k(bad.P_out_gaia), 'badChiLit': k(bad.chi2_tess_Plit), 'badChiG': k(bad.chi2_tess_Pgaia), 'badN': k(bad.n_tess)})
    m['giesChi'] = k(ex[ex.ref == 'G15'].iloc[0].chi2_tess_Plit)
    m.update({'complElig': pct(inj['typical']['eligible']), 'complEff': pct(inj['typical']['efficiency']),
              'gofTrue': k(n['gof_true_shift'][0]), 'gofShift': k(n['gof_true_shift'][1]), 'NmultiAB': k(n['multi_AB']),
              'edgeLtte': f"{n['edge_ltte_median'][0]:.1f}", 'noedgeLtte': f"{n['edge_ltte_median'][1]:.1f}"})
    eight = ex[ex.name == 'KIC 8192840'].iloc[0]
    m.update({'eightChiLit': k(eight.chi2_tess_Plit), 'eightChiG': k(eight.chi2_tess_Pgaia), 'eightPlit': k(eight.P_lit),
              'eightPg': k(eight.P_out_gaia)})
    pub = pd.read_csv(HERE / 'triples_catalog.csv').set_index('gaia_dr4_source_id')
    keplerok = [2135203138210361984, 2101042991264326912, 2076013163123350656]
    m['Nkepout'] = ['none', 'one', 'two', 'all'][int((~pub.loc[keplerok, 'validated']).sum())]
    m['kepoutPwo'] = ' and '.join(f"{x:.2f}" for x in sorted(pub.loc[keplerok][~pub.loc[keplerok, 'validated']].p_wo))
    dr_, injt = n['detection_rates'], n['injection']['typical']
    for key_, types in (('cuSB', ['SB1']), ('cuASB', ['AstroSpectroSB1']), ('cuAstro', ['Orbital', 'OrbitalAlternative'])):
        nn, dd = sum(dr_[t_]['n'] for t_ in types), sum(dr_[t_]['det'] for t_ in types)
        net = n['net_rates'][{'cuSB': 'SB1', 'cuASB': 'AstroSpectroSB1', 'cuAstro': 'astrometric'}[key_]] * nn
        c_ = injt[{'cuSB': 'SB1', 'cuASB': 'AstroSpectroSB1', 'cuAstro': 'astrometric'}[key_]]
        m[key_] = pct(np.hypot(np.sqrt(dd) / net, np.sqrt(c_ * (1 - c_) / (5 * nn)) / c_))   # Poisson on detections, binomial on completeness
    rob = pub[pub.grade.isin(['A', 'B']) & pub.robust]
    m['Nnearthr'] = k(int(rob.p_wo.between(0.008, 0.012, inclusive='left').sum()))   # within 2 sigma (binomial, 10000 orbits) of 0.01
    m['ratMatch'] = m['ratMatcha'] if m['ratMatcha'] == m['ratMatchc'] else f"{m['ratMatcha']}--{m['ratMatchc']}"
    m['ampPab'] = (f"{m['ampPa']}\\% in both bins" if m['ampPa'] == m['ampPb'] else f"{m['ampPa']}\\% and {m['ampPb']}\\% in the same bins")
    abp = pub[pub.grade.isin(['A', 'B'])]
    m['Gbright'] = f"{abp.G_dr4.min():.1f}"; m['Gbrightid'] = str(abp.G_dr4.idxmin())
    new_ = abp[abp.first_report]
    assert abp.loc[abp.G_dr4.idxmin(), 'known_multiple'] and new_.G_dr4.idxmin() == 3186122738649706240, 'brightest-system sentence'
    fapf = lambda v: '<0.001' if v < 0.001 else f'{v:.3f}'  # noqa: E731
    m['fapKICeight'] = f"{pub.loc[2076013163123350656, 'p_wo']:.2f}"                    # KIC 8192840, confirmed by Kepler
    mu = pub.loc[5318034351368394496]                                                     # robust AstroSpectroSB1, i_out ~ 53 deg
    words = lambda v: 'below 0.001' if v < 0.001 else f'{v:.3f}'  # noqa: E731
    m['muIout'] = f"{mu.i_out_deg:.0f}"; m['muFap'] = words(mu.p_wo); m['muPhi'] = f"{90 - mu.i_out_deg - 10:.0f}"
    hd = pub.loc[5307540956005282560]
    m['hdFap'] = words(hd.p_wo); m['hdGroups'] = f"{int(hd.epoch_groups)}"
    (HERE / 'numbers.tex').write_text('% written by stats.py\n' + ''.join(f'\\newcommand{{\\{a}}}{{{b}}}\n' for a, b in m.items()))


if __name__ == '__main__':
    main()
