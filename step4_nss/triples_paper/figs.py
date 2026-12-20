#!/usr/bin/env python3
"""Figures of the paper (run stats.py first): fig_examples, fig_periods, fig_amplitude (.pdf and .png)."""
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import triples as T  # noqa: E402

BLUE, ORANGE, GREY, INK, INK2 = '#257de0', '#f47230', '#b8b8b8', '#191919', '#666666'
SPEC = ['AstroSpectroSB1', 'SB1']
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight'})
cat = pd.read_csv(HERE.parent / 'triples_results' / 'catalog.csv')
cand = pd.read_csv(T.OUT / 'candidates.csv').set_index('source_id')
ab = cat[cat.grade.isin(['A', 'B'])]
NUM = __import__('json').load(open(HERE / 'numbers.json'))


def save(fig, name):
    fig.savefig(HERE / f'{name}.pdf'); fig.savefig(HERE / f'{name}.png', dpi=150); plt.close(fig)


def examples():
    """Representative delay curves, not only the best: the two robust grade-A systems with the lowest false-alarm
    probability, the two grade-A systems at the median of chi2_quad - chi2_LTTE, and the two three-group grade-B
    systems at that median."""
    pub = pd.read_csv(HERE / 'triples_catalog.csv').set_index('gaia_dr4_source_id')
    a = ab.set_index('source_id').join(pub[['p_wo']].rename(columns={'p_wo': 'fap'}))
    best = list(a[(a.grade == 'A') & a.robust].sort_values(['fap', 'dq'], ascending=[True, False]).index[:2])   # ties: largest dq
    gA = a[(a.grade == 'A') & ~a.index.isin(best)].sort_values('dq')
    medA = list(gA.index[len(gA) // 2: len(gA) // 2 + 2])
    gB = a[(a.grade == 'B') & (a.groups == 3)].sort_values('dq')
    medB = list(gB.index[len(gB) // 2: len(gB) // 2 + 2])
    picks = [(best, 'best grade A'), (medA, 'median grade A'), (medB, 'median grade B, three groups')]
    fig, axs = plt.subplots(3, 2, figsize=(7.2, 6.6))
    for row, (ids, label) in enumerate(picks):
        for col, sid in enumerate(ids):
            ax = axs[row, col]
            r, tm = cand.loc[sid], pd.read_csv(T.OUT / 'timing' / f'{sid}.csv').dropna(subset=['t', 'dt', 'err'])
            t, y, w = tm.t.values, tm.dt.values, 1 / tm.err.values ** 2
            X = np.c_[np.ones_like(t), t - t.mean(), T.zchunk(tm, r)]
            p = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
            tt = np.linspace(t.min() - 60, t.max() + 60, 3000)
            ax.plot(tt, p[2] * T.z_days(tt, r) * 1440, color=BLUE, lw=1.5)
            ax.errorbar(t, (y - p[0] - p[1] * (t - t.mean())) * 1440, tm.err * 1440, fmt='o', ms=3.5, color=INK, mfc='white',
                        mew=1, elinewidth=0.8)
            kind = 'spec.' if r.solution_type in SPEC else 'astr.'
            kind += {2076286902851413376: ', KIC 4848423'}.get(sid, '')     # the Kepler system of Sect. 4.3
            fp = '< 0.001' if a.loc[sid].fap < 0.001 else f'= {a.loc[sid].fap:.3f}'
            ax.set_title(f'{label}: {sid} ({kind})\n$P_{{\\rm in}}$ = {r.P_in:.3f} d, $P_{{\\rm out}}$ = {r.period:.0f} d, '
                         f'$p_{{\\rm wo}}$ {fp}', fontsize=7, color=INK, loc='left')
            ax.set_ylabel('delay (min)')
    for ax in axs[-1]:
        ax.set_xlabel('BJD $-$ 2457000')
    fig.tight_layout()
    save(fig, 'fig_examples')
    return picks


def detection():
    """|A|/sigma_A against chi2_quad - chi2_LTTE for every fitted system, with its true Gaia orbit and with the orbit
    shifted by a quarter period; the dashed lines are the detection thresholds."""
    import json
    res = {}
    for line in open(T.OUT / 'ltte.jsonl'):
        r = json.loads(line)
        res[r['source_id']] = r
    true, wrong = [], []
    for s, r in res.items():
        if r.get('A') is None or s not in cand.index:
            continue
        tm = pd.read_csv(T.OUT / 'timing' / f'{s}.csv').dropna(subset=['t', 'dt', 'err'])
        if len(tm) < 5:
            continue
        o = cand.loc[s].copy()
        f0 = T.ltte_fit(tm, o)
        o['t_periastron'] += 0.25 * o.period
        f1 = T.ltte_fit(tm, o)
        for lst, f in ((true, f0), (wrong, f1)):
            if f['chi2_ltte'] / max(f['dof'], 1) < 5:
                lst.append((abs(f['A']) / f['sA'], f['chi2_quad'] - f['chi2_ltte']))
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    for lst, col, lab in ((wrong, ORANGE, 'orbit shifted by $P_{\\rm out}/4$'), (true, BLUE, 'true Gaia orbit')):
        v = np.array(lst)
        ax.scatter(np.clip(v[:, 0], 0.1, None), np.clip(v[:, 1], 0.1, None), s=3, color=col, lw=0, alpha=0.6, label=f'{lab} ({len(v):,})',
                   rasterized=True)
    ax.axvline(5, color=INK2, ls='--', lw=0.8); ax.axhline(25, color=INK2, ls='--', lw=0.8)
    ax.set(xscale='log', yscale='log', xlabel=r'$|A|/\sigma_A$', ylabel=r'$\chi^2_{\rm quad}-\chi^2_{\rm LTTE}$', xlim=(0.1, 300), ylim=(0.1, 1e5))
    ax.legend(frameon=False, fontsize=6.5, loc='lower right', markerscale=3)
    save(fig, 'fig_detection')


def periods():
    """Inner versus outer period: all candidates sent to TESS, and the graded detections."""
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    ax.scatter(cand.P_in, cand.period, s=1, color=GREY, lw=0, label='pairings', rasterized=True)
    for g, mk in (('B', 'o'), ('A', 'o')):
        s = ab[ab.grade == g]
        ax.scatter(s.P_in, s.P_out, s=9, marker=mk, facecolor='white' if g == 'B' else BLUE, edgecolor=BLUE, lw=0.7,
                   label=f'grade {g}')
    k = ab[ab.known_triple]
    ax.scatter(k.P_in, k.P_out, s=28, marker='s', facecolor='none', edgecolor=ORANGE, lw=0.9, label='already known')
    x = np.array([0.1, 30])
    ax.plot(x, 5 * x, color=INK2, lw=0.8, ls='--')
    ax.text(12, 40, r'$P_{\rm out} = 5P_{\rm in}$', fontsize=7, color=INK2, rotation=38)
    ax.set(xscale='log', yscale='log', xlabel=r'$P_{\rm in}$ (d)', ylabel=r'$P_{\rm out}$ (d)', xlim=(0.15, 30), ylim=(20, 5000))
    ax.legend(frameon=False, fontsize=7, loc='lower left', markerscale=1.2)
    save(fig, 'fig_periods')


def amplitude():
    """Fitted light-travel amplitude A with the true Gaia orbit and with the orbit shifted by 1/4 and 3/4 period."""
    null = pd.read_csv(HERE / 'null_detections.csv')
    ntr = null.trial.nunique()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    bins = np.linspace(0, 3, 25)
    real = ab[~ab.solution_type.isin(SPEC)].A.abs()
    nul = null[~null.solution_type.isin(SPEC)].A.abs()
    a1.hist(real, bins, color=BLUE, label=f'true orbit ({len(real)})', rwidth=0.88)
    a1.hist(nul, bins, weights=np.full(len(nul), 1 / ntr), color=ORANGE, histtype='step', lw=1.5, label=f'wrong orbit, mean of {ntr} ({len(nul) / ntr:.0f})')
    a1.set(xlabel='$|A|$', ylabel='systems', title='astrometric outer orbits')
    bins = np.linspace(-2, 2, 21)
    real = ab[ab.solution_type.isin(SPEC)].A
    nul = null[null.solution_type.isin(SPEC)].A
    a2.hist(real, bins, color=BLUE, label=f'true orbit ({len(real)})', rwidth=0.88)
    a2.hist(nul, bins, weights=np.full(len(nul), 1 / ntr), color=ORANGE, histtype='step', lw=1.5, label=f'wrong orbit, mean of {ntr} ({len(nul) / ntr:.1f})')
    a2.axvline(0, ymax=0.7, color=INK2, lw=0.6)
    a2.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    a2.set(xlabel='$A$', title='spectroscopic outer orbits')
    for ax in (a1, a2):
        ax.title.set_fontsize(8); ax.title.set_color(INK); ax.title.set_ha('left'); ax.title.set_x(0)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.legend(frameon=False, fontsize=7, loc='upper right')
    fig.tight_layout()
    save(fig, 'fig_amplitude')


def inclination():
    """(a, b) Cumulative |cos i_out| of the pairings and of the matched control (random orientations: diagonal);
    (c) fraction of outer orbits within 5.7 deg of edge-on against the period ratio, pairings and matched control."""
    d = pd.read_csv(HERE / 'incl_cos.csv')
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, kind, title in ((axs[0], 'Orbital', 'Orbital solutions'), (axs[1], 'AstroSpectroSB1', 'AstroSpectroSB1 solutions')):
        x = NUM['inclination'][kind]
        for st, col, lab, ls in (('matched_control', GREY, f"matched control\n({x['control_n']:,})", '-'),
                                 ('pairings', BLUE, f"around eclipsing\nbinaries ({x['n']:,})", '-')):
            v = np.sort(d[(d.kind == kind) & (d.set == st)].abs_cos_i.values)
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=1.6, ls=ls, label=lab)
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=':')
        ax.set(xlabel=r'$|\cos i_{\rm out}|$', xlim=(0, 1), ylim=(0, 1))
        ax.set_title(title, fontsize=7.5, color=INK, loc='left')
        ax.legend(frameon=False, fontsize=6, loc='lower right', handlelength=1.2, borderaxespad=0.2)
    axs[0].set_ylabel('cumulative fraction')
    br = NUM['inclination']['Orbital']['by_ratio']
    labs = list(br)
    xs = np.arange(len(labs))
    y = [br[k]['low'] for k in labs]
    lo = [br[k]['low'] - br[k]['low_ci'][0] for k in labs]
    hi = [br[k]['low_ci'][1] - br[k]['low'] for k in labs]
    axs[2].errorbar(xs, y, yerr=[lo, hi], fmt='o', color=BLUE, ms=5, capsize=2, label='around eclipsing binaries')
    axs[2].plot(xs, [br[k]['m_low'] for k in labs], 's', color=GREY, ms=5, label='matched control')
    axs[2].set_xticks(xs, ['<300', '300–1000', '>1000'], fontsize=6.5)
    axs[2].set(xlabel=r'$P_{\rm out}/P_{\rm in}$', ylabel=r'fraction with $|\cos i_{\rm out}|<0.1$', ylim=(0, 0.4), xlim=(-0.5, 2.5))
    axs[2].set_title('Orbital solutions', fontsize=7.5, color=INK, loc='left')
    axs[2].legend(frameon=False, fontsize=6, loc='upper right', handletextpad=0.3, borderaxespad=0.2)
    for ax, lab in zip(axs, 'abc'):
        ax.text(-0.02, 1.08, f'({lab})', transform=ax.transAxes, fontsize=8, color=INK, fontweight='bold', ha='right')
    fig.tight_layout()
    save(fig, 'fig_inclination')


if __name__ == '__main__':
    print('examples:', examples())
    detection()
    periods()
    amplitude()
    inclination()
