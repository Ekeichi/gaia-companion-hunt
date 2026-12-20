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
    """Eclipse delays and the Gaia light-travel curve: the three new grade-A systems of each kind with the largest
    preference for the Gaia orbit over a quadratic ephemeris."""
    new = ab[(ab.grade == 'A') & ~ab.known_triple]
    picks = (list(new[new.solution_type.isin(SPEC)].nlargest(3, 'dq').source_id)
             + list(new[~new.solution_type.isin(SPEC)].nlargest(3, 'dq').source_id))
    fig, axs = plt.subplots(3, 2, figsize=(7.2, 6.4), sharex=False)
    for k, sid in enumerate(picks):
        ax = axs[k % 3, k // 3]
        r, tm = cand.loc[sid], pd.read_csv(T.OUT / 'timing' / f'{sid}.csv').dropna()
        t, y, w = tm.t.values, tm.dt.values, 1 / tm.err.values ** 2
        X = np.c_[np.ones_like(t), t - t.mean(), T.z_days(t, r)]
        p = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
        tt = np.linspace(t.min() - 60, t.max() + 60, 3000)
        ax.plot(tt, p[2] * T.z_days(tt, r) * 1440, color=BLUE, lw=1.5)
        ax.errorbar(t, (y - p[0] - p[1] * (t - t.mean())) * 1440, tm.err * 1440, fmt='o', ms=3.5, color=INK, mfc='white',
                    mew=1, elinewidth=0.8)
        kind = 'spectroscopic' if r.solution_type in SPEC else 'astrometric'
        ax.set_title(f'{sid}, {kind}\n$P_{{\\rm in}}$ = {r.P_in:.3f} d, $P_{{\\rm out}}$ = {r.period:.0f} d',
                     fontsize=7.5, color=INK, loc='left')
        ax.set_ylabel('delay (min)')
    for ax in axs[-1]:
        ax.set_xlabel('BJD $-$ 2457000')
    fig.tight_layout()
    save(fig, 'fig_examples')
    return picks


def periods():
    """Inner versus outer period: all candidates sent to TESS, and the graded detections."""
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    ax.scatter(cand.P_in, cand.period, s=1, color=GREY, lw=0, label='candidates', rasterized=True)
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
    a1.hist(nul, bins, weights=np.full(len(nul), 1 / ntr), color=ORANGE, label=f'wrong orbit, mean of {ntr} ({len(nul) / ntr:.0f})', rwidth=0.88)
    a1.set(xlabel='$|A|$', ylabel='systems', title='astrometric outer orbits')
    bins = np.linspace(-2, 2, 21)
    real = ab[ab.solution_type.isin(SPEC)].A
    nul = null[null.solution_type.isin(SPEC)].A
    a2.hist(real, bins, color=BLUE, label=f'true orbit ({len(real)})', rwidth=0.88)
    a2.hist(nul, bins, weights=np.full(len(nul), 1 / ntr), color=ORANGE, label=f'wrong orbit, mean of {ntr} ({len(nul) / ntr:.1f})', rwidth=0.88)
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
    """Cumulative distribution of |cos i_out|: random orientations give a straight line; the eclipsing inner orbit is edge-on."""
    d = pd.read_csv(HERE / 'incl_cos.csv')
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, kind, title in ((axs[0], 'Orbital', 'astrometric outer orbits'), (axs[1], 'AstroSpectroSB1', 'astrometric + spectroscopic')):
        for st, col, lab, ls in (('control', GREY, 'all DR4 orbits of this type', '-'), ('pairings', BLUE, 'orbits around an eclipsing binary', '-'),
                                 ('detections', ORANGE, 'confirmed by eclipse timing', '--')):
            v = np.sort(d[(d.kind == kind) & (d.set == st)].abs_cos_i.values)
            nn = NUM['inclination'][kind][st]['n']
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=1.6, ls=ls, label=f'{lab} ({nn:,})')
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=':')
        ax.set(xlabel=r'$|\cos i_{\rm out}|$', xlim=(0, 1), ylim=(0, 1))
        ax.set_title(title, fontsize=8, color=INK, loc='left')
        ax.legend(frameon=False, fontsize=6.5, loc='lower right')
    axs[0].set_ylabel('cumulative fraction')
    fig.tight_layout()
    save(fig, 'fig_inclination')


if __name__ == '__main__':
    print('examples:', examples())
    periods()
    amplitude()
    inclination()
