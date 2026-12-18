#!/usr/bin/env python3
"""Corrected search after Claude's review.

Fixes two independent defects:

(1) PERIOD GRID.  The old grid was uniform in log P:
        150 points from 0.25 to 40 yr  ->  d(logP) = 0.0345
    A periodogram peak has width ~1/baseline in FREQUENCY, so the
    requirement is d(nu) <= 1/(5*baseline) = 0.0364 /yr.  With a
    log-uniform grid d(nu) = 0.0345 * nu, which at P = 0.5 yr (nu = 2)
    is 0.069 /yr -- nearly twice too coarse.  Fixed by gridding uniformly
    in nu = 1/P.

(2) MEAN ANOMALY.  The old search scanned M0 on a coarse grid (6 or 24
    points) and kept only the best cell.  At e = 0.73 the chi2 is a very
    sharp function of M0 (periastron is a spike), so a coarse scan both
    biases chi2 upward AND can push the minimum to a wrong period before
    any refinement happens.  Fixed by refining M0 continuously for EVERY
    (P, e) cell: coarse scan + golden section.
"""
import numpy as np
import sys
sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H

BASELINE_YR = 5.5           # Gaia DR4 / epochalypse baseline
N_PER_PEAK = 5.0            # Claude's requirement


def period_grid(P_min=0.10, P_max=40.0, n_per_peak=N_PER_PEAK,
                baseline=BASELINE_YR):
    """Grid uniform in frequency nu = 1/P with >= n_per_peak points per peak."""
    dnu = 1.0 / (baseline * n_per_peak)
    nu = np.arange(1.0 / P_max, 1.0 / P_min + 0.5 * dnu, dnu)
    return 1.0 / nu, dnu


def old_grid(P_min=0.10, P_max=40.0, n=150):
    return np.exp(np.linspace(np.log(P_min), np.log(P_max), n))


def grid_report():
    Pn, dnu = period_grid()
    Po = old_grid()
    L = []
    L.append("=" * 92)
    L.append("CLAUDE'S POINT 2 -- IS THE PERIOD GRID FINE ENOUGH?")
    L.append("=" * 92)
    L.append("")
    L.append(f"  peak width in frequency        ~ 1/baseline = "
             f"{1/BASELINE_YR:.4f} /yr")
    L.append(f"  required step (>= {N_PER_PEAK:.0f} pts/peak) dnu <= "
             f"{1/(BASELINE_YR*N_PER_PEAK):.4f} /yr")
    L.append("")
    L.append(f"  NOTE: the range must COVER the published period of the test")
    L.append(f"  cases -- HD 114762 has P = 83.9 d = 0.230 yr, so the earlier")
    L.append(f"  P_min = 0.25 yr EXCLUDED it.  Now P_min = {Pn.min():.3f} yr "
             f"({Pn.min()*365.25:.1f} d).")
    L.append("")
    L.append(f"  NEW grid (uniform in nu): {len(Pn)} points, "
             f"dnu = {dnu:.4f} /yr  -> {1/(BASELINE_YR*dnu):.1f} pts/peak  OK")
    L.append(f"      P range {Pn.min():.3f} .. {Pn.max():.2f} yr")
    L.append("")
    do = np.diff(1.0 / Po[::-1])          # dnu for the log-uniform grid
    L.append(f"  OLD grid (uniform in log P): {len(Po)} points")
    L.append(f"      dnu ranges {do.min():.4f} .. {do.max():.4f} /yr")
    worst = max(BASELINE_YR * do.max(), 0)
    L.append(f"      at the SHORT-period end dnu = {do.max():.4f} /yr -> only "
             f"{1/(BASELINE_YR*do.max()):.1f} pts/peak")
    bad = (do > 1.0 / (BASELINE_YR * N_PER_PEAK)).sum()
    L.append(f"      {bad} of {len(do)} intervals are TOO COARSE "
             f"({100*bad/len(do):.1f} %)")
    L.append("")
    L.append("  VERDICT: Claude was right. The old grid is fine above P ~ 1 yr")
    L.append("  and up to ~2x too coarse below it. The new grid is uniform in nu")
    L.append(f"  and satisfies the criterion everywhere by construction.")
    L.append("")
    return "\n".join(L), Pn


# ------------------------------------------------------------------ chi2
def chi2_at(P, e, M0, t, psi, pfac, y, w):
    D = H.full_columns(t, psi, pfac, P, e, M0)
    c, p = H.wls_chi2(D, y, w)
    return c, p


GOLD = (np.sqrt(5.0) - 1.0) / 2.0


def refine_m0(P, e, t, psi, pfac, y, w, n_coarse=16, n_gold=14):
    """Continuous M0 refinement for ONE (P, e) cell."""
    if e < 1e-9:
        c, p = chi2_at(P, e, 0.0, t, psi, pfac, y, w)
        return c, 0.0, p, 1
    m0s = np.linspace(0.0, 2 * np.pi, n_coarse, endpoint=False)
    cs = np.empty(n_coarse)
    for i, m in enumerate(m0s):
        cs[i] = chi2_at(P, e, m, t, psi, pfac, y, w)[0]
    k = int(np.argmin(cs))
    a = m0s[(k - 1) % n_coarse]
    b = m0s[(k + 1) % n_coarse]
    if b <= a:
        b += 2 * np.pi
    c1 = b - GOLD * (b - a)
    c2 = a + GOLD * (b - a)
    f1 = chi2_at(P, e, c1 % (2 * np.pi), t, psi, pfac, y, w)[0]
    f2 = chi2_at(P, e, c2 % (2 * np.pi), t, psi, pfac, y, w)[0]
    for _ in range(n_gold):
        if f1 < f2:
            b, c2, f2 = c2, c1, f1
            c1 = b - GOLD * (b - a)
            f1 = chi2_at(P, e, c1 % (2 * np.pi), t, psi, pfac, y, w)[0]
        else:
            a, c1, f1 = c1, c2, f2
            c2 = a + GOLD * (b - a)
            f2 = chi2_at(P, e, c2 % (2 * np.pi), t, psi, pfac, y, w)[0]
    M0 = 0.5 * (a + b) % (2 * np.pi)
    c, p = chi2_at(P, e, M0, t, psi, pfac, y, w)
    return c, M0, p, n_coarse + n_gold + 1


def _golden(f, lo, hi, n=14):
    c1 = hi - GOLD * (hi - lo)
    c2 = lo + GOLD * (hi - lo)
    f1, f2 = f(c1), f(c2)
    for _ in range(n):
        if f1 < f2:
            hi, c2, f2 = c2, c1, f1
            c1 = hi - GOLD * (hi - lo)
            f1 = f(c1)
        else:
            lo, c1, f1 = c1, c2, f2
            c2 = lo + GOLD * (hi - lo)
            f2 = f(c2)
    return 0.5 * (lo + hi)


def refine_em(P, t, psi, pfac, y, w, e0, M0_0, n_alt=4, n_gold=14):
    """Alternating 1-D golden-section refinement in e and M0.

    Needed because the chi2 well is narrow in e AS WELL AS in M0 at high
    eccentricity: on BH3 at P = 4235.86 d, e = 0.7282 gives chi2/dof = 3.05
    while the next e-grid point (0.75) explodes.  Refining M0 alone is not
    enough.
    """
    e, M0 = e0, M0_0 % (2 * np.pi)
    n = 1
    for _ in range(n_alt):
        lo, hi = max(0.0, e - 0.15), min(0.945, e + 0.15)
        if hi - lo > 1e-5:
            e = _golden(lambda x: chi2_at(P, x, M0, t, psi, pfac, y, w)[0],
                        lo, hi, n_gold)
            n += n_gold
        M0 = _golden(lambda x: chi2_at(P, e, x % (2 * np.pi),
                                       t, psi, pfac, y, w)[0],
                     M0 - 2 * np.pi / 16.0, M0 + 2 * np.pi / 16.0,
                     n_gold) % (2 * np.pi)
        n += n_gold
    c, p = chi2_at(P, e, M0, t, psi, pfac, y, w)
    return c, e, M0, p, n


def search(t, psi, pfac, y, sigma, P_grid=None, eccs=None, verbose=False):
    """Full corrected search. Returns the null chi2 and the best solution."""
    w = 1.0 / sigma**2
    if P_grid is None:
        P_grid, _ = period_grid()
    if eccs is None:
        eccs = np.array([0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9])
    chi2_null, _ = H.wls_chi2(H.astro_columns(t, psi, pfac), y, w)
    # stage 1: coarse (P, e) with continuous M0
    cells = []
    neval = 0
    for P in P_grid:
        for e in eccs:
            c, M0, p, n = refine_m0(P, e, t, psi, pfac, y, w)
            neval += n
            cells.append((c, P, e, M0))
    cells.sort(key=lambda z: z[0])
    # stage 2: joint (e, M0) refinement, starting from the best cells
    best = (np.inf, None)
    for c0, P, e, M0 in cells[:12]:
        c, er, M0r, p, n = refine_em(P, t, psi, pfac, y, w, e, M0)
        neval += n
        if c < best[0]:
            best = (c, dict(P=P, e=er, M0=M0r, p=p))
    # stage 3: refine the best P locally too
    if best[1] is not None:
        P0 = best[1]['P']
        e0, M00 = best[1]['e'], best[1]['M0']

        def chiP(x):
            cc, ee, MM, pp, _ = refine_em(x, t, psi, pfac, y, w, e0, M00,
                                          n_alt=2, n_gold=10)
            return cc
        Pn = _golden(chiP, P0 * 0.97, P0 * 1.03, 12)
        cc, ee, MM, pp, _ = refine_em(Pn, t, psi, pfac, y, w, e0, M00,
                                      n_alt=4, n_gold=14)
        neval += 12 * 2 * 10 + 4 * 2 * 14
        if cc < best[0]:
            best = (cc, dict(P=Pn, e=ee, M0=MM, p=pp))
    dchi2 = chi2_null - best[0]
    out = best[1]
    out['chi2'] = best[0]
    out['chi2_null'] = chi2_null
    out['dchi2'] = dchi2
    out['a0'] = float(H.a1_from_coeffs(out['p'][5:9]))
    out['n_eval'] = neval
    if verbose:
        print(f"    search: {neval} chi2 evaluations")
    return out


def period_profile(t, psi, pfac, y, sigma, P_grid=None, eccs=None):
    """chi2 and a0 as a function of P, each minimised over (e, M0)."""
    w = 1.0 / sigma**2
    if P_grid is None:
        P_grid, _ = period_grid()
    if eccs is None:
        eccs = np.array([0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9])
    chi2_null, _ = H.wls_chi2(H.astro_columns(t, psi, pfac), y, w)
    rows = []
    for P in P_grid:
        # coarse (e, M0), then joint refinement -- same reason as in search()
        cells = []
        for e in eccs:
            c, M0, p, n = refine_m0(P, e, t, psi, pfac, y, w, n_gold=10)
            cells.append((c, e, M0))
        cells.sort(key=lambda z: z[0])
        best = None
        for c0, e, M0 in cells[:4]:
            c, er, M0r, p, n = refine_em(P, t, psi, pfac, y, w, e, M0,
                                         n_alt=4, n_gold=12)
            if best is None or c < best[0]:
                best = (c, er, M0r, p)
        rows.append(dict(P=P, chi2=best[0], e=best[1], M0=best[2],
                         a0=float(H.a1_from_coeffs(best[3][5:9])),
                         dchi2=chi2_null - best[0]))
    return chi2_null, rows
