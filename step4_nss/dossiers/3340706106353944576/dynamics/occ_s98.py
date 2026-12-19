"""Robustness of the S98 eclipse disappearance (candidate occultation of the inner EB by the giant).
  A. depth of every predicted eclipse 3988.5-4003 (tc fixed by the LTTE ephemeris), 5 photometric variants;
  B. red noise of the depth estimate: scatter of the nominal eclipses after 3996.6 (see printout);
  C. null test in neighbour stars of the same camera/CCD (QLP SAP, own photometry on TESSCut) at the real eclipse times.
     The depth fit is linear in the template, so an injected eclipse is always recovered as null + (-1): what matters is
     whether systematics give |null| ~ 1 (an 'anti-eclipse' able to cancel a real one) in the window where eclipses vanish;
  D. flux step target vs neighbours (QLP SAP / SYS_RM), with the momentum dump at ~3995.6 marked.
Writes s98_depths.csv, s98_injection.csv, s98.png."""
import glob, json
import numpy as np, pandas as pd
from astropy.io import fits
from common import DATA, ltte_eb
from timing import build_template, PIPES, HW, WIN

NB = f'{DATA}/nb'               # TESS light curves of nearby stars (scattered-light check)
BAD = 1 | 4 | 8 | 32 | 128            # attitude tweak, coarse/Earth point, desaturation, manual exclude (stray-light flags kept)
p = json.load(open('ltte_results.json'))['baseline']['ltte']['p']
spoc = [PIPES[s]['SPOC_PDC']() for s in ('S71', 'S72')]
TM = {k: build_template(spoc, k, np.mean(ltte_eb(np.concatenate([t for t, _ in spoc]), 0.88))) for k in ('pri', 'sec')}


def tpred(n, ph):
    t = p[0] + p[1] * (n + ph) + (p[2] if ph == 0.5 else 0.0)
    return t + ltte_eb(np.array([t]), p[3])[0]


def qlp(fn, col):
    d = fits.open(fn)[1].data
    t, f, q = d['TIME'], d[col].astype(float), d['QUALITY']
    m = np.isfinite(t) & np.isfinite(f) & ((q & BAD) == 0) & (f > 0)
    return t[m], f[m] / np.nanmedian(f[m])


def own(fn, r_ap):
    d = fits.open(fn)[1].data
    t, F, q = d['TIME'], d['FLUX'].astype(float), d['QUALITY']
    m = np.isfinite(t) & np.all(np.isfinite(F), axis=(1, 2)) & ((q & BAD) == 0) & (np.nansum(F, axis=(1, 2)) != 0)
    t, F = t[m], F[m]
    yy, xx = np.mgrid[:F.shape[1], :F.shape[2]]
    cy, cx = np.unravel_index(np.argmax(np.nanmedian(F[::20], 0)), F.shape[1:])
    rr = np.hypot(yy - cy, xx - cx)
    ap, bk = rr <= r_ap, rr >= 4.5
    f = F[:, ap].sum(1) - ap.sum() * np.median(F[:, bk], axis=1)
    return t, f / np.median(f)


def depth(t, f, tc, kind):
    """Eclipse depth in units of the template depth (1 = nominal) at fixed tc, local quadratic baseline."""
    m = np.abs(t - tc) < WIN
    dt, ff = t[m] - tc, f[m]
    if np.sum(np.abs(dt) < 0.05) < 10 or np.sum(dt < -HW) < 10 or np.sum(dt > HW) < 10:
        return np.nan, np.nan
    X = np.vstack([np.ones_like(dt), dt, dt**2, -TM[kind][0](dt)]).T
    c, *_ = np.linalg.lstsq(X, ff, rcond=None)
    s2 = np.sum((ff - X @ c)**2) / (len(ff) - 4)
    return c[3] / c[0] / TM[kind][1], np.sqrt(np.linalg.inv(X.T @ X)[3, 3] * s2) / c[0] / TM[kind][1]


def inject(t, f, tcs_kinds):
    g = np.ones_like(f)
    for tc, k in tcs_kinds:
        g += TM[k][1] * TM[k][0](t - tc)          # template is negative (-1 at mid-eclipse)
    return f * g


def eclipse_list(t_lo, t_hi, phases=((0.0, 'pri'), (0.5, 'sec'))):
    n0 = int((t_lo - p[0]) / p[1]) - 1
    return [(tpred(n, ph), k) for n in range(n0, n0 + int((t_hi - t_lo) / p[1]) + 3) for ph, k in phases if t_lo <= tpred(n, ph) <= t_hi]


if __name__ == '__main__':
    q98 = f'{DATA}/tess/qlp98.fits'; c98 = glob.glob(f'{DATA}/tess/x98/*.fits')[0]
    var = {'own_r1.5': own(c98, 1.5), 'own_r2.5': own(c98, 2.5), 'own_r3.5': own(c98, 3.5),
           'QLP_SAP': qlp(q98, 'SAP_FLUX'), 'QLP_SYS_RM': qlp(q98, 'SYS_RM_FLUX')}
    t_b, f_b = var['own_r2.5']
    # background per pixel from the cutout annulus, to quantify the scattered light at each eclipse
    d = fits.open(c98)[1].data; F = d['FLUX'].astype(float); tt = d['TIME']
    yy, xx = np.mgrid[:11, :11]; rr = np.hypot(yy - 5, xx - 5)
    ok = np.isfinite(tt) & (np.nansum(F, axis=(1, 2)) != 0)
    bkg = np.median(F[ok][:, rr >= 4.5], axis=1); tb = tt[ok]
    star = np.median(F[ok][:, rr <= 2.5].sum(1)[(tb > 3997) & (tb < 4000)] - 21 * np.median(bkg[(tb > 3997) & (tb < 4000)]))
    rows = []
    for tc, k in eclipse_list(3988.4, 4004):
        row = dict(t=tc, kind=k, bkg_excess_over_star=float((np.interp(tc, tb, bkg) - np.median(bkg[(tb > 3997) & (tb < 4000)])) * 21 / star))
        for name, (t, f) in var.items():
            row[name], row[name + '_err'] = depth(t, f, tc, k)
        rows.append(row)
    D = pd.DataFrame(rows); D.to_csv('s98_depths.csv', index=False, float_format='%.3f')
    print('A. depth / nominal at predicted eclipses (negative = eclipse present; -1 = nominal):')
    print(D.round(2).to_string())

    inj = []
    # C. neighbours: QLP SAP (Tmag 7.9-9.2, same camera/CCD) and own photometry of TESSCut neighbours, real eclipse times
    real = eclipse_list(3988.4, 4004)
    nb_files = [fn for fn in sorted(glob.glob(f'{NB}/qlp98_*.fits')) if 7.9 <= fits.getheader(fn).get('TESSMAG', 0) <= 9.2]
    for fn in nb_files:
        t, f = qlp(fn, 'SAP_FLUX'); fi = inject(t, f, real)
        for tc, k in real:
            a, e = depth(t, fi, tc, k); a0, _ = depth(t, f, tc, k)
            inj.append(dict(star=fits.getheader(fn)['TICID'], lc='QLP_SAP', t=tc, kind=k, null=a0, err=e))
    for fn in glob.glob(f'{NB}/x_cut98_*/*.fits'):
        t, f = own(fn, 2.5); fi = inject(t, f, real)
        for tc, k in real:
            a, e = depth(t, fi, tc, k); a0, _ = depth(t, f, tc, k)
            inj.append(dict(star=fn.split('x_cut98_')[1].split('/')[0], lc='own_r2.5', t=tc, kind=k, null=a0, err=e))
    I = pd.DataFrame(inj); I.to_csv('s98_injection.csv', index=False, float_format='%.3f')
    I['win'] = pd.cut(I.t, [3988, 3992.2, 3995.2, 3996.4, 4004], labels=['3988-3992.2 (heavy stray light)', '3992.2-3995.2 (eclipses missing)', '3995.2-3996.4', '3996.4-4004'])
    print('\nB/C. null depth (units of the nominal eclipse depth) where no eclipse exists; a systematic able to hide an eclipse needs ~ +1')
    print(I[I.star != 'target'].groupby(['lc', 'win'], observed=True).null.describe()[['count', '50%', 'std', 'min', 'max']].round(2).to_string())
    for name in var:
        post = D[D.t > 3996.6][name]
        print(f'B. {name:11s}: eclipses after 3996.6 depth {post.mean():+.2f} +- {post.std():.2f} (scatter); 3992.5-3994.9 mean {D[(D.t > 3992.4) & (D.t < 3995)][name].mean():+.2f}')

    # D. flux step across the candidate egress, target vs neighbours (median flux 3993.0-3995.3 vs 3996.4-3999, in %)
    step = lambda t, f: 100 * (np.median(f[(t > 3993.0) & (t < 3995.3)]) / np.median(f[(t > 3996.4) & (t < 3999)]) - 1)
    print('\nD. flux(3993.0-3995.3)/flux(3996.4-3999) - 1, %  [a real occultation of the EB predicts about -2 % in the TESS band]')
    for name in ('own_r1.5', 'own_r2.5', 'own_r3.5', 'QLP_SAP', 'QLP_SYS_RM'):
        print(f'   target {name:11s} {step(*var[name]):+.2f}')
    for col in ('SAP_FLUX', 'SYS_RM_FLUX'):
        v = np.array([step(*qlp(fn, col)) for fn in nb_files])
        print(f'   neighbours QLP {col:11s}: median {np.median(v):+.2f}, 16-84% {np.percentile(v, 16):+.2f} / {np.percentile(v, 84):+.2f}, N = {len(v)}')
    for fn in glob.glob(f'{NB}/x_cut98_*/*.fits'):
        print(f'   neighbour own_r2.5 {fn.split("x_cut98_")[1][:9]}: {step(*own(fn, 2.5)):+.2f}')

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for name, off in (('own_r2.5', 0), ('QLP_SAP', -0.02), ('QLP_SYS_RM', -0.04)):
        t, f = var[name]; m = (t > 3988.4) & (t < 4003)
        ax[0].plot(t[m], f[m] + off, ',', label=name)
    for tc, k in real:
        ax[0].axvline(tc, color='r' if k == 'pri' else 'orange', lw=0.4)
    ax[0].set_ylim(0.93, 1.02); ax[0].legend(markerscale=20, fontsize=8); ax[0].set_ylabel('norm. flux (offsets)')
    ax[1].errorbar(D.t, -D['own_r2.5'], D['own_r2.5_err'], fmt='o', label='own r=2.5'); ax[1].errorbar(D.t + 0.03, -D['QLP_SAP'], D['QLP_SAP_err'], fmt='s', label='QLP SAP')
    ax[1].axhline(1, ls=':'); ax[1].axhline(0, ls=':'); ax[1].set_ylim(-0.5, 1.6); ax[1].set_ylabel('eclipse depth / nominal'); ax[1].legend(fontsize=8)
    ax[2].semilogy(tb, bkg, 'k,'); ax[2].set_ylabel('background e-/s/px'); ax[2].set_xlabel('BTJD'); ax[2].axvline(3995.6, color='g', lw=0.8)
    ax[2].set_xlim(3988.3, 4004)
    plt.tight_layout(); plt.savefig('s98.png', dpi=90)
