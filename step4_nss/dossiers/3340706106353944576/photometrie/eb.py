"""(1) Eclipsing-binary detection and characterisation per TESS sector, pipeline LC and own TESScut aperture LC.
BLS (likelihood) on 0.3-12 d, then odd/even test at 2*P_BLS, trapezoid fit of primary and secondary.
usage: eb.py  -> prints table, writes eb_sectors.json and eb_fold.png"""
import json, sys, numpy as np
from astropy.timeseries import BoxLeastSquares
from scipy.optimize import curve_fit
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from common import cut_lc, hlsp, flatten, fold
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = __file__.rsplit('/', 1)[0]


def trap(ph, dep, t14, t23, c):
    """trapezoid dip centred on c (phase units); t14 total, t23 flat-bottom width (phase units)."""
    t23 = np.clip(t23, 0, t14)
    x = np.abs(ph - c)
    ing = (t14 - t23) / 2
    return 1 - dep * np.clip((t14 / 2 - x) / np.maximum(ing, 1e-6), 0, 1)


def fit_ecl(ph, f, c0, P):
    m = np.abs(ph - c0) < 0.15
    p0 = [0.005, 0.12, 0.03, c0]
    try:
        p, cv = curve_fit(trap, ph[m], f[m], p0=p0, bounds=([0, 0.02, 0, c0 - 0.05], [0.05, 0.3, 0.3, c0 + 0.05]))
        e = np.sqrt(np.diag(cv))
    except Exception:
        return None
    r = f[m] - trap(ph[m], *p)
    return dict(depth_ppm=p[0] * 1e6, e_depth=e[0] * 1e6, T14_h=p[1] * P * 24, e_T14=e[1] * P * 24,
                T23_h=min(p[2], p[1]) * P * 24, phase=p[3], e_phase=e[3], rms_ppm=np.std(r) * 1e6, n=int(m.sum()))


res, folds = {}, []
for sec in [6, 71, 72, 98, 1751]:
    for src in ['hlsp', 'cut']:
        t, y, lab = hlsp(sec) if src == 'hlsp' else (*cut_lc(sec), 'TESScut r=2.5px')
        f, _ = flatten(t, y, 0.5)
        ok = np.isfinite(f)
        t, f = t[ok], f[ok]
        s = 1.4826 * np.median(np.abs(f - np.median(f)))
        ok = f < 1 + 5 * s                       # drop upward outliers only
        t, f = t[ok], f[ok]
        bls = BoxLeastSquares(t, f, dy=np.full(len(f), s))
        r = bls.autopower([0.06, 0.1, 0.15], minimum_period=0.3, maximum_period=12, objective='likelihood', frequency_factor=0.5)
        i = np.argmax(r.power)
        Pb, t0, dur = r.period[i], r.transit_time[i], r.duration[i]
        snr = r.depth_snr[i]
        # second pass: mask both eclipses at P = 2 Pb and re-flatten so the dips are not eaten by the filter
        P = 2 * Pb
        tt, yy, lab = hlsp(sec) if src == 'hlsp' else (*cut_lc(sec), 'TESScut r=2.5px')
        f2, _ = flatten(tt, yy, 0.6, mask=np.abs(fold(tt, t0, Pb)) < 0.1)
        ok = np.isfinite(f2)
        tt, f2 = tt[ok], f2[ok]
        ok = f2 < 1 + 5 * s
        tt, f2 = tt[ok], f2[ok]
        ph = fold(tt, t0, P)
        ph2 = np.where(ph < -0.25, ph + 1, ph)   # secondary around +0.5
        e1, e2 = fit_ecl(ph2, f2, 0.0, P), fit_ecl(ph2, f2, 0.5, P)
        # which one is deeper -> primary
        if e1 and e2 and e2['depth_ppm'] > e1['depth_ppm']:
            e1, e2 = e2, e1
            t0 = t0 + e1['phase'] * P
            e1['phase'], e2['phase'] = 0.0, (e2['phase'] - e1['phase']) % 1
        oot = np.abs(fold(tt, t0, Pb)) > 0.12
        key = f'S{sec}_{src}'
        res[key] = dict(source=lab, n=int(len(tt)), span_d=float(np.ptp(tt)), P_BLS=float(Pb), BLS_depth_snr=float(snr), BLS_dur_h=float(dur * 24),
                        P_true=float(P), t0=float(t0), oot_rms_ppm=float(np.std(f2[oot]) * 1e6), prim=e1, sec=e2)
        folds.append((key, ph2, f2, P))
        d1 = e1['depth_ppm'] if e1 else np.nan; d2 = e2['depth_ppm'] if e2 else np.nan
        print(f"{key:11s} n={len(tt):6d} P_BLS={Pb:.5f} SNR={snr:6.1f} -> P={P:.5f}  prim {d1:5.0f}±{e1['e_depth']:.0f} T14={e1['T14_h']:.2f}h T23={e1['T23_h']:.2f}h"
              f" | sec {d2:5.0f}±{e2['e_depth']:.0f} T14={e2['T14_h']:.2f}h phase={e2['phase']:.4f}±{e2['e_phase']:.4f} | oot rms {res[key]['oot_rms_ppm']:.0f}")

json.dump(res, open(f'{HERE}/eb_sectors.json', 'w'), indent=1, default=float)
fig, ax = plt.subplots(2, 5, figsize=(22, 8), sharey=True)
for a, (k, ph, f, P) in zip(ax.T.ravel(), folds):
    a.plot(ph, (f - 1) * 1e3, ',', color='0.6')
    b = np.linspace(-0.25, 0.75, 201); idx = np.digitize(ph, b)
    a.plot((b[1:] + b[:-1]) / 2, [np.median((f[idx == j] - 1) * 1e3) if np.any(idx == j) else np.nan for j in range(1, len(b))], 'k-')
    a.set_title(k); a.set_ylim(-7, 3); a.set_xlabel(f'phase (P={P:.5f} d)')
ax[0, 0].set_ylabel('flux - 1 [ppt]'); plt.tight_layout(); plt.savefig(f'{HERE}/eb_fold.png', dpi=80)
