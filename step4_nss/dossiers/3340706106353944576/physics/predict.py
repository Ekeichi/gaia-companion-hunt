"""Band-by-band predictions for a given inner pair (logAge, M_a, M_b, i_in): light fraction of the pair f_X (giant from the best
SED fit on the same isochrone, with A_V and distance free), diluted primary/secondary eclipse depths, and the fractions that a
high-resolution spectrum would see. usage: predict.py logAge Ma Mb inc"""
import sys, numpy as np
import iso, ebfit, sed

la, Ma, Mb, inc = map(float, sys.argv[1:5])
I = sed.I
A, B = iso.ms_star(I, la, Ma), iso.ms_star(I, la, Mb)
G_, RSUN, MSUN, DAY = 6.674e-11, 6.957e8, 1.989e30, 86400.
a = (G_ * (Ma + Mb) * MSUN * (1.1857112 * DAY)**2 / (4 * np.pi**2))**(1 / 3) / RSUN
ra, rb = A['Rad'] / a, B['Rad'] / a
d0 = np.cos(np.radians(inc))                                    # projected separation at conjunction (units of a)
beta_a = ebfit.blocked(np.array([d0 / ra]), rb / ra)[0]          # fraction of a's flux hidden at mid-primary
beta_b = ebfit.blocked(np.array([d0 / rb]), ra / rb)[0]
# giant: best SED model at this age with this pair (s = 1)
best = None
sel = np.where(np.isclose(I['logAge'], la, atol=1e-3) & (I['label'] >= 2) & (I['label'] <= 7) & (I['Teff'] > 4100) & (I['Teff'] < 5000))[0]
Fd = sed.flux(A, sed.AV) + sed.flux(B, sed.AV)
for j in sel:
    g = {k: v[j] for k, v in I.items()}
    mod = -2.5 * np.log10(sed.flux(g, sed.AV) + Fd)
    chi = np.sum(((sed.m_obs[None, None] - mod[None] - sed.MU[:, None, None]) / sed.sig)**2, -1) + ((sed.MU - sed.mu0) / sed.smu)[:, None]**2
    k = np.unravel_index(np.argmin(chi), chi.shape)
    if best is None or chi[k] < best[0]:
        best = (chi[k], j, sed.AV[k[1]], sed.MU[k[0]])
chi, j, av, mu = best
g = {k: v[j] for k, v in I.items()}
print(f'pair: Ma={Ma} (R={A["Rad"]:.2f}, Teff={A["Teff"]:.0f}) Mb={Mb} (R={B["Rad"]:.2f}, Teff={B["Teff"]:.0f}), a={a:.2f} Rsun, i={inc}; '
      f'hidden at mid-eclipse: {beta_a*100:.0f}% of a, {beta_b*100:.0f}% of b')
print(f'giant (best SED at logt={la}): M={g["Mass"]:.2f} Teff={g["Teff"]:.0f} R={g["Rad"]:.1f} logL={g["logL"]:.2f} stage={int(g["label"])}; '
      f'A_V={av:.2f} mu={mu:.3f}; SED chi2={chi:.1f}')
print(f'{"band":5s} {"lam_eff":>7s} {"f_pair":>7s} {"f_a":>6s} {"f_b":>6s} {"prim.depth":>10s} {"sec.depth":>9s}')
lam = {'U': 365, 'B': 440, 'g_s': 475, 'V': 550, 'G_BP': 520, 'G': 640, 'r_s': 620, 'R': 650, 'TESS': 800, 'G_RP': 780, 'I': 800, 'i_s': 760, 'z_s': 900, 'J': 1250, 'Ks': 2150}
for b in ('U', 'B', 'g_s', 'G_BP', 'V', 'r_s', 'G', 'R', 'i_s', 'G_RP', 'TESS', 'I', 'z_s', 'J', 'Ks'):
    Fg = 10**(-0.4 * (g[b] + av * g['k' + b])); Fa = 10**(-0.4 * (A[b] + av * A['k' + b])); Fb = 10**(-0.4 * (B[b] + av * B['k' + b]))
    T = Fg + Fa + Fb
    print(f'{b:5s} {lam[b]:5d}nm {100*(Fa+Fb)/T:6.2f}% {100*Fa/T:5.2f}% {100*Fb/T:5.2f}% {1e3*beta_a*Fa/T:8.2f}mmag~ {1e3*beta_b*Fb/T:7.2f}mmag~')
