"""Robustness of the power excess: same PSD for several reductions (pipeline vs own TESScut photometry; EB model
subtracted vs eclipses masked) and for the residual EB power alone (template injected into noise-free sampling).
usage: seis_check.py -> seis_check.png, prints the mean PSD in 8-14, 14-22, 22-30 uHz"""
import sys, glob, json, numpy as np
from astropy.io import fits
from astropy.timeseries import LombScargle
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from common import hlsp, cut_lc, D
from seis import prep, psd, f_eb, model, tpl, P, T0, A, tau
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = __file__.rsplit('/', 1)[0]


def qlp(sec, tmin=-np.inf):
    f = (glob.glob(f'{D}/tess/hlsp_qlp*s{sec:04d}*.fits') + [f'{D}/tess/qlp98.fits'])[0] if sec != 98 else f'{D}/tess/qlp98.fits'
    d = fits.open(f)[1].data
    t, y, q = d['TIME'], d['DET_FLUX'].astype(float), d['QUALITY']
    ok = np.isfinite(t) & np.isfinite(y) & (q == 0) & (t > tmin)
    return t[ok], y[ok] / np.median(y[ok])


def cut98():
    t, y = cut_lc(98)
    return t[t > 3996.7], y[t > 3996.7]


def resid(t, y, mask_ecl=False):
    tt = t - A * tau(t)
    sh = 1 - model(tt, tpl, P, T0)
    if mask_ecl:
        m = sh == 0
        t, y, sh = t[m], y[m], sh[m]
    s = np.linalg.lstsq(np.vstack([np.ones_like(t), -sh]).T, y, rcond=None)[0]
    r = y / (s[0] - s[1] * sh) - 1
    seg = np.concatenate([[0], np.cumsum(np.diff(t) > 0.5)])
    for k in np.unique(seg):
        mm = seg == k
        if mm.sum() > 50:
            r[mm] -= np.polyval(np.polyfit(t[mm] - t[mm].mean(), r[mm], 2), t[mm] - t[mm].mean())
    ok = np.abs(r) < 6 * 1.4826 * np.median(np.abs(r))
    return t[ok], r[ok] * 1e6


if __name__ == '__main__':
    cases = {}
    for lab, fn in [('S71+72 SPOC sub', lambda: [hlsp(71)[:2], hlsp(72)[:2]]), ('S71+72 QLP sub', lambda: [qlp(71), qlp(72)]),
                    ('S71+72 cut sub', lambda: [cut_lc(71), cut_lc(72)]), ('S98 QLP sub', lambda: [qlp(98, 3996.7)]),
                    ('S98 cut sub', lambda: [cut98()]),
                    ('S6 QLP sub', lambda: [hlsp(6)[:2]])]:
        parts = fn()
        for mask in [False, True]:
            tt, rr = zip(*[resid(t, y, mask) for t, y in parts])
            t, r = np.concatenate(tt), np.concatenate(rr)
            cases[lab.replace('sub', 'masked') if mask else lab] = (t, r)
    # pure-EB residual test: template sampled at S98 times, scaled 3% wrong in depth -> what power leaks near 2 f_EB?
    t98 = cases['S98 QLP sub'][0]
    fake = 1 - 0.03 * (1 - model(t98 - A * tau(t98), tpl, P, T0))
    cases['S98 fake 3% depth error'] = (t98, (fake / np.median(fake) - 1) * 1e6)
    fig, ax = plt.subplots(figsize=(11, 7))
    print(f'{"case":28s} {"n":>6s} {"rms":>5s}  <PSD> 8-14   14-22   22-30   100-200 uHz  (EB harmonics +-0.4 uHz excluded)')
    for lab, (t, r) in cases.items():
        if 'SPOC' not in lab and 'QLP' not in lab and 'cut' not in lab and 'fake' not in lab:
            continue
        fr, p, _ = psd(t, r)
        keep = np.ones_like(fr, bool)
        for k in range(1, 40):
            keep &= np.abs(fr - k * f_eb) > 0.4
        band = lambda a, b: np.mean(p[keep & (fr > a) & (fr < b)])
        print(f'{lab:28s} {len(t):6d} {np.std(r):5.0f}  {band(8,14):9.0f} {band(14,22):7.0f} {band(22,30):7.0f} {band(100,200):7.0f}')
        sm = np.convolve(np.where(keep, p, np.nan), np.ones(30) / 30, mode='same')
        ax.loglog(fr, sm, lw=1, label=lab)
    for k in range(1, 6):
        ax.axvline(k * f_eb, color='k', lw=0.4, ls=':')
    ax.set_xlim(3, 300); ax.set_ylim(1, 1e5); ax.legend(fontsize=7); ax.set_xlabel('uHz'); ax.set_ylabel('PSD ppm^2/uHz')
    plt.tight_layout(); plt.savefig(f'{HERE}/seis_check.png', dpi=75)
