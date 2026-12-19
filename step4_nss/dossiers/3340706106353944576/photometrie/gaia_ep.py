"""(3) Gaia DR4 epoch photometry (G, BP, RP): Lomb-Scargle per band, then the TESS eclipse template (shape fixed,
ephemeris from TESS + Gaia-orbit light-time) scaled per band: depth ratio s_band = depth_band / depth_TESS.
A hot binary diluted by the K giant gives s_BP > s_G > s_RP ~ s_TESS. Time: obs_time is BJD(TCB) - 2455197.5.
usage: gaia_ep.py -> gaia_ep.json, gaia_ep.png"""
import json, sys, numpy as np, pandas as pd
from astropy.timeseries import LombScargle
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from common import D
from ephem import model
from ltte_check import tau
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = __file__.rsplit('/', 1)[0]
J = json.load(open(f'{HERE}/ephem.json'))
tpl = [J['template'][k] for k in ['d1', 'd2', 't14a', 't23a', 't14b', 't23b', 'phase2']]
# LTTE-corrected linear ephemeris (A = M1/M2 free, 5 sectors), so that the extrapolation back to 2014-2019 is right
S = J['sectors']; E_ = np.array([r['E'] for r in S], float); T = np.array([r['Tmin'] for r in S]); w = 1 / np.array([r['err'] for r in S])**2
X = np.vstack([np.ones_like(E_), E_, tau(T)]).T
cv = np.linalg.inv(X.T @ (X * w[:, None])); b = cv @ X.T @ (w * T)
T0, P, A = b
print(f'ephemeris (LTTE removed): T0={T0:.5f} P={P:.8f} ± {np.sqrt(cv[1,1]):.8f}  A={A:.3f}; '
      f'phase error at BTJD 800: {np.sqrt(cv[1,1])*abs(800-T0)/P*1440:.1f} min')
ep = pd.read_parquet(f'{D}/ep_phot.parquet')
res = {}
fig, ax = plt.subplots(2, 3, figsize=(18, 8))
for j, band in enumerate(['g', 'bp', 'rp']):
    t = ep[f'{band}_obs_time'].values - 1802.5          # -> BTJD (TCB vs TDB difference < 1 min, ignored)
    f = ep[f'{band}_flux'].values; e = ep[f'{band}_flux_error'].values
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e)
    t, f, e = t[ok], f[ok], e[ok]
    med = np.median(f); f, e = f / med, e / med
    # 5-sigma clip on MAD, iterated against the eclipse model below
    tt = t - A * tau(t)                                    # remove light-time of the binary
    shape = 1 - model(tt, tpl, P, T0)                      # TESS-band dip profile (positive)
    keep = np.ones_like(f, bool)
    for _ in range(3):
        Xb = np.vstack([np.ones(keep.sum()), -shape[keep]]).T
        cf, *_ = np.linalg.lstsq(Xb / e[keep, None], f[keep] / e[keep], rcond=None)
        r = f - (cf[0] - cf[1] * shape)
        s = 1.4826 * np.median(np.abs(r[keep]))
        keep = np.abs(r) < 5 * s
    Xb = np.vstack([np.ones(keep.sum()), -shape[keep]]).T
    cf, *_ = np.linalg.lstsq(Xb / e[keep, None], f[keep] / e[keep], rcond=None)
    r = f[keep] - Xb @ cf
    chi2r = np.sum((r / e[keep])**2) / (keep.sum() - 2)
    C = np.linalg.inv((Xb / e[keep, None]).T @ (Xb / e[keep, None])) * max(chi2r, 1)
    # separate primary / secondary scales
    sh1 = 1 - model(tt, [tpl[0], 0] + tpl[2:], P, T0); sh2 = 1 - model(tt, [0, tpl[1]] + tpl[2:], P, T0)
    X2 = np.vstack([np.ones(keep.sum()), -sh1[keep], -sh2[keep]]).T
    c2, *_ = np.linalg.lstsq(X2 / e[keep, None], f[keep] / e[keep], rcond=None)
    C2 = np.linalg.inv((X2 / e[keep, None]).T @ (X2 / e[keep, None])) * max(chi2r, 1)
    # null test: same fit with the template shifted by a quarter period (no eclipses there)
    shq = 1 - model(tt + P / 4, tpl, P, T0)
    Xq = np.vstack([np.ones(keep.sum()), -shq[keep]]).T
    cq, *_ = np.linalg.lstsq(Xq / e[keep, None], f[keep] / e[keep], rcond=None)
    # null distribution: same fit after shuffling the fluxes among epochs (destroys any phase coherence)
    rng = np.random.default_rng(42); nul = []
    for _ in range(4000):
        fp = rng.permutation(f[keep] / e[keep] * e[keep]); ep_ = e[keep]
        cn, *_ = np.linalg.lstsq(Xb / ep_[:, None], fp / ep_, rcond=None); nul.append(cn[1])
    nul = np.array(nul)
    ls = LombScargle(t[keep], f[keep], e[keep])
    fr, pw = ls.autopower(minimum_frequency=0.02, maximum_frequency=5, samples_per_peak=50)
    top = np.argsort(pw)[::-1]
    peaks = []
    for i in top:
        if all(abs(fr[i] - p) > 0.002 for p, _ in peaks):
            peaks.append((fr[i], pw[i]))
        if len(peaks) == 5:
            break
    n_in = int(np.sum(shape[keep] > 0.3 * tpl[1]))
    res[band] = dict(n=int(keep.sum()), n_clipped=int((~keep).sum()), n_in_eclipse=n_in, err_med_ppm=float(np.median(e) * 1e6),
                     scale=float(cf[1]), e_scale=float(np.sqrt(C[1, 1])), red_chi2=float(chi2r),
                     scale_prim=float(c2[1]), e_prim=float(np.sqrt(C2[1, 1])), scale_sec=float(c2[2]), e_sec=float(np.sqrt(C2[2, 2])),
                     null_quarter_shift=float(cq[1]), shuffle_null_sd=float(nul.std()), shuffle_p=float(np.mean(nul >= cf[1])), ls_peaks=[(float(1 / p), float(q)) for p, q in peaks], fap_top=float(ls.false_alarm_probability(peaks[0][1])))
    o = res[band]
    print(f"{band.upper():2s}: n={o['n']} (clipped {o['n_clipped']}, in-eclipse {n_in}), sigma={o['err_med_ppm']:.0f} ppm, red.chi2={chi2r:.2f}  "
          f"depth/TESS = {o['scale']:.2f} ± {o['e_scale']:.2f}  [prim {o['scale_prim']:.2f}±{o['e_prim']:.2f}, sec {o['scale_sec']:.2f}±{o['e_sec']:.2f}]  shuffle null: sd={o['shuffle_null_sd']:.2f}, p={o['shuffle_p']:.4f}")
    print('     LS top periods [d]: ' + ', '.join(f'{p:.5f} ({q:.2f})' for p, q in o['ls_peaks']) + f'  FAP(top)={o["fap_top"]:.1e}')
    ax[0, j].plot(fr, pw, 'k-', lw=0.6); ax[0, j].axvline(2 / P, color='r', ls=':'); ax[0, j].axvline(1 / P, color='b', ls=':')
    ax[0, j].set_xlabel('frequency [1/d]'); ax[0, j].set_title(f'Gaia {band.upper()} Lomb-Scargle (red: 2/P_EB, blue: 1/P_EB)')
    ph = ((tt - T0) / P + 0.25) % 1 - 0.25
    ax[1, j].errorbar(ph[keep], (f[keep] - cf[0]) * 1e3, e[keep] * 1e3, fmt='o', ms=3, color='k')
    g = np.linspace(-0.25, 0.75, 1000)
    ax[1, j].plot(g, -cf[1] * (1 - model(T0 + g * P, tpl, P, T0)) * 1e3, 'r-')
    ax[1, j].set_xlabel('phase'); ax[1, j].set_ylabel('flux - 1 [ppt]'); ax[1, j].set_title(f'{band.upper()}: depth = {o["scale"]:.2f} x TESS')
if 'bp' in res and 'rp' in res:
    rt = res['bp']['scale'] / res['rp']['scale']
    er = rt * np.hypot(res['bp']['e_scale'] / res['bp']['scale'], res['rp']['e_scale'] / res['rp']['scale'])
    res['bp_over_rp'] = [rt, er]
    print(f'depth ratio BP/RP = {rt:.2f} ± {er:.2f}')
plt.tight_layout(); plt.savefig(f'{HERE}/gaia_ep.png', dpi=75)
json.dump(res, open(f'{HERE}/gaia_ep.json', 'w'), indent=1)
