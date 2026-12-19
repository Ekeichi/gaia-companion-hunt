"""Out-of-eclipse modulation of the EB (diluted): fit cos(2x), cos(x), sin(x) harmonics to phases > 0.09 from both eclipses,
then compare with the Morris & Naftilan ellipsoidal prediction for candidate pairs -> implied binary light fraction f_T."""
import numpy as np
import lc
secs = lc.load()
_, _, _, (tc, f) = lc.fold(secs)
ph0 = 0.7877
x = 2 * np.pi * (np.mod(tc - lc.T0, lc.P) / lc.P - ph0)
dist = np.minimum(np.abs(((x / (2 * np.pi)) + 0.5) % 1 - 0.5), np.abs(((x / (2 * np.pi))) % 1 - 0.5))
for cut in (0.08, 0.09, 0.10, 0.12):
    m = dist > cut
    X = np.vstack([np.ones(m.sum()), np.cos(2 * x[m]), np.cos(x[m]), np.sin(x[m]), np.sin(2 * x[m])]).T
    c, *_ = np.linalg.lstsq(X, f[m], rcond=None)
    r = f[m] - X @ c
    # errors from residual scatter, inflated for red noise by sqrt(N/N_cycles-ish) -> use per-sector jackknife below
    print(f'cut {cut:.2f}: N={m.sum()}  A_ell = {-c[1]*1e6:6.1f} ppm  cos(x) = {c[2]*1e6:+6.1f}  sin(x) = {c[3]*1e6:+6.1f}  sin(2x) = {c[4]*1e6:+6.1f} ppm')
m = dist > 0.09
for k in secs:
    pass
# jackknife over sectors
vals = []
t_all = np.concatenate([s[0] for s in secs.values()]); lab = np.concatenate([[k] * len(s[0]) for k, s in secs.items()])
for k in secs:
    mm = m & (lab != k)
    X = np.vstack([np.ones(mm.sum()), np.cos(2 * x[mm]), np.cos(x[mm]), np.sin(x[mm]), np.sin(2 * x[mm])]).T
    c, *_ = np.linalg.lstsq(X, f[mm], rcond=None); vals.append(-c[1] * 1e6)
    print(f'   without {k:6s}: A_ell = {-c[1]*1e6:.1f} ppm')
n = len(vals); print(f'jackknife sigma = {np.sqrt((n-1)/n*np.sum((np.array(vals)-np.mean(vals))**2)):.1f} ppm')
alpha = 0.15 * (15 + 0.6) * (1 + 0.4) / (3 - 0.6)
print(f'\nMorris & Naftilan alpha = {alpha:.2f}; predicted undiluted ellipsoidal semi-amplitude and implied f_T = A_obs/A_pred:')
for lab_, Ma, Mb, Ra, Rb, Ta, Tb, inc, a in (('1.17+1.17 (equal, logt 9.15)', 1.17, 1.17, 1.17, 1.17, 6400, 6400, 83.6, 6.26),
                                             ('1.40+1.05 (logt 9.2)', 1.40, 1.05, 1.61, 0.99, 7019, 6093, 80.7, 6.36),
                                             ('1.45+1.16 (logt 9.0)', 1.45, 1.16, 1.52, 1.13, 7323, 6408, 81.4, 6.47),
                                             ('1.25+1.05 (logt 9.15)', 1.25, 1.05, 1.31, 1.00, 6700, 6100, 83.0, 6.17)):
    ra, rb = Ra / a, Rb / a
    La, Lb = Ra**2 * (Ta / 6000)**3.1, Rb**2 * (Tb / 6000)**3.1          # TESS-band weights (S ~ T^3.1 near 800 nm)
    Aa = alpha * (Mb / Ma) * ra**3 * np.sin(np.radians(inc))**2
    Ab = alpha * (Ma / Mb) * rb**3 * np.sin(np.radians(inc))**2
    A = (La * Aa + Lb * Ab) / (La + Lb)
    print(f'   {lab_:30s}: r_a={ra:.3f} r_b={rb:.3f}  A_und = {A*100:.2f}%  -> f_T = {np.mean(vals)/1e6/A*100:.2f}%')
