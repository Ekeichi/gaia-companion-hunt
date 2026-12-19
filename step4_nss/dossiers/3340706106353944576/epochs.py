"""RV residuals against the DR4 orbit, conjunction times, and Gaia G photometry near the conjunctions."""
import numpy as np, pyarrow.parquet as pq

P, e, K, gam = 857.4602, 0.290324, 20.3934, 32.80143
w = np.radians(322.6313)
inc = np.radians(87.73)
tp_rel = -307.6639

def nu_of(t, tp):
    M = 2 * np.pi * (t - tp) / P
    E = M.copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))

rv = pq.read_table('ep_rv.parquet').to_pandas().sort_values('obs_time_rv')
t, v, s = rv.obs_time_rv.values, rv.radial_velocity.values, rv.radial_velocity_error.values
good = rv.rv_validity_flag.values.astype(bool)
print('RV epochs', len(t), 'valid', good.sum(), 'span', t.min().round(1), t.max().round(1), 'd; outlier_status', sorted(set(rv.outlier_status)))
best = None
for ref_name, ref in [('J2010', 0.0), ('J2016.0', 2191.5), ('J2017.5', 2739.375)]:
    tp = ref + tp_rel
    model = gam + K * (np.cos(w + nu_of(t, tp)) + e * np.cos(w))
    r = (v - model)[good]
    print(f'  t_peri ref {ref_name:8s}: rms resid = {r.std():6.2f} km/s')
    if best is None or r.std() < best[0]:
        best = (r.std(), ref_name, tp, v - model)
rms, ref_name, tp, res = best
print(f'best ref {ref_name}: residuals (km/s):', np.round(res, 2))
print('  median |res| =', np.median(np.abs(res[good])).round(3), ' errors median', np.median(s).round(3),
      ' chi2/dof =', (np.sum((res[good] / s[good])**2) / (good.sum() - 5)).round(2))
# jitter needed
for j in (0, 0.1, 0.2, 0.3, 0.5, 1.0):
    print(f'   jitter {j}: chi2/dof={np.sum(res[good]**2 / (s[good]**2 + j**2)) / (good.sum() - 5):.2f}')

# conjunctions: omega+nu = 90 deg (primary farthest, companion in front) and 270 deg (giant in front of companion)
nus = {'companion in front (w+nu=90)': np.radians(90) - w, 'giant in front (w+nu=270)': np.radians(270) - w}
a_rel_rsun = (3.9 * (P / 365.25)**2)**(1 / 3) * 215.032
ph = pq.read_table('ep_phot.parquet').to_pandas()
tg, gm = ph.g_obs_time.values, ph.g_mag.values
ok = np.isfinite(gm)
print(f'\nG epochs: {ok.sum()}/{len(gm)}  median G={np.median(gm[ok]):.4f}  std={np.std(gm[ok]):.4f}  MAD={np.median(np.abs(gm[ok]-np.median(gm[ok]))):.4f}  span {tg[ok].min():.0f}-{tg[ok].max():.0f}')
for name, nu in nus.items():
    nu = np.mod(nu, 2 * np.pi)
    E = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu / 2))
    M = E - e * np.sin(E)
    tc = tp + M / (2 * np.pi) * P
    r = a_rel_rsun * (1 - e**2) / (1 + e * np.cos(nu))
    b = r * np.cos(inc)
    vsky = 2 * np.pi * a_rel_rsun**2 * np.sqrt(1 - e**2) / (P * r)   # Rsun/day
    for R in (22.4, 23.7):
        dur = 2 * np.sqrt(max(R**2 - b**2, 0)) / vsky
        print(f'{name}: r={r:.0f} Rsun, impact b={b:.1f} Rsun (i err +-0.35 deg -> +-{r*np.radians(0.35):.1f}), R1={R}: duration {dur:.1f} d')
    tcs = tc + P * np.arange(-3, 6)
    for c in tcs:
        near = ok & (np.abs(tg - c) < 6)
        if c > tg.min() - 10 and c < tg.max() + 10:
            print(f'   conj at t={c:.1f} (BJD {c+2455197.5:.1f}): G epochs within 6 d:', np.round(tg[near] - c, 2), np.round(gm[near] - np.median(gm[ok]), 4))
    print('   future windows (BJD):', [round(c + 2455197.5, 1) for c in tcs if c + 2455197.5 > 2461393])
