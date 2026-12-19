"""Colour of the eclipsing light: scale the TESS EB model (shape from the free fit) to Gaia DR4 G, BP, RP epoch photometry.
s_X = (eclipse amplitude in X)/(in TESS) ~ f_X / f_T, the binary's light fraction in band X relative to TESS."""
import os
import numpy as np, pyarrow.parquet as pq
import lc, ebfit

p = [0.7877, 0.2677, 0.2151, 70.83, 0.6607, 0.0501, 0.0023, -0.0003]   # free-fit TESS solution (diluted, relative to mean)
ep = pq.read_table(os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'data', 'hd245040'), 'ep_phot.parquet')).to_pandas()
rng = np.random.default_rng(1)
for band in ('g', 'bp', 'rp'):
    t = ep[f'{band}_obs_time'].values - 1802.5                            # Gaia time (BJD-2455197.5) -> BTJD
    f, e = ep[f'{band}_flux'].values, ep[f'{band}_flux_error'].values
    ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
    if band == 'g':
        ok &= ep['g_n_obs'].values >= 6
    t, f, e = t[ok], f[ok], e[ok]
    f, e = f / np.median(f) - 1, e / np.median(f)
    tc = t + lc.A_LTTE * lc.z1c(t)
    ph = np.mod(tc - lc.T0, lc.P) / lc.P
    keep = np.ones(len(f), bool)                                          # iterative 4-sigma (MAD) clip around the scaled model
    for _ in range(5):
        m = ebfit.model(ph[keep], *p); X = np.vstack([np.ones(keep.sum()), m]).T
        c, *_ = np.linalg.lstsq(X, f[keep], rcond=None)
        r = f - np.vstack([np.ones(len(f)), ebfit.model(ph, *p)]).T @ c
        keep = np.abs(r) < 4 * 1.4826 * np.median(np.abs(r[keep]))
    nclip = (~keep).sum(); t, f, e, ph = t[keep], f[keep], e[keep], ph[keep]
    def fit(dph=0.0, idx=None):
        idx = np.arange(len(f)) if idx is None else idx
        m = ebfit.model(ph[idx], p[0] + dph, *p[1:])
        X = np.vstack([np.ones(len(idx)), m]).T
        c, *_ = np.linalg.lstsq(X, f[idx], rcond=None)
        r = f[idx] - X @ c
        return c, r
    # phase check: scan a phase offset (P extrapolated ~1500-2000 cycles back from TESS)
    dphs = np.linspace(-0.05, 0.05, 101)
    chis = [np.sum(fit(d)[1]**2) for d in dphs]
    dbest = dphs[int(np.argmin(chis))]
    c, r = fit(0.0)
    sig = np.std(r)
    cov = np.linalg.inv(np.vstack([np.ones(len(f)), ebfit.model(ph, *p)]).T.T @ np.vstack([np.ones(len(f)), ebfit.model(ph, *p)]).T) * sig**2
    boots = [fit(0.0, rng.integers(0, len(f), len(f)))[0][1] for _ in range(2000)]
    in_ecl = np.sum(np.abs(((ph - p[0] + 0.25) % 0.5) - 0.25) < 0.06)
    print(f'{band.upper():2s}: N={len(f)} ({nclip} clipped) (in eclipse: {in_ecl}), rms resid {sig*1e6:.0f} ppm (median formal err {np.median(e)*1e6:.0f}); '
          f'scale s = {c[1]:.2f} +- {np.sqrt(cov[1,1]):.2f} (bootstrap {np.std(boots):.2f}); best phase offset {dbest:+.3f} (chi2 at 0: +{(np.sum(r**2)-min(chis))/sig**2:.1f})')

# expectations from the isochrone pairs (sed.py / ebphys.py): s_X = f_X/f_T
print('expected s_X: equal 1.15+1.15 Msun pair (6400 K): s_G = 1.30, s_BP = 1.78, s_RP = 1.01; eclipsing light with the giant colour: s = 1 in all bands')
