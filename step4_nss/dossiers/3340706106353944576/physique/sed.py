"""Three-component SED: giant (any evolved point of a PARSEC isochrone) + two dwarfs of the SAME isochrone whose masses follow
from the giant mass via the Gaia mass function (M2 = dwarf pair, q_in = M_b/M_a). Free: age, giant point, A_V, distance modulus
(prior from the parallax), plus a scale s on the dwarfs' flux (s=0: giant alone; s=1: isochrone pair).
Prints the dwarfs' flux fraction per band for the accepted models."""
import numpy as np
from scipy.optimize import brentq
import iso

I = iso.load()
# observed photometry (Vega except sloan = AB); err already includes catalogue error; floor added below
OBS = [('B_T', 11.630, 0.115, 'Tycho-2'), ('V_T', 10.043, 0.048, 'Tycho-2'),
       ('B', 11.096, 0.038, 'APASS'), ('V', 9.716, 0.05, 'APASS (single-obs err)'), ('g_s', 10.412, 0.040, 'APASS'),
       ('r_s', 9.254, 0.05, 'APASS'), ('i_s', 8.823, 0.05, 'APASS'),
       ('B', 11.080, 0.005, 'Gaia XP synth (GSPC)'), ('V', 9.755, 0.003, 'GSPC'), ('R', 9.025, 0.002, 'GSPC'), ('I', 8.353, 0.002, 'GSPC'),
       ('g_s', 10.413, 0.004, 'GSPC'), ('r_s', 9.295, 0.002, 'GSPC'), ('i_s', 8.838, 0.002, 'GSPC'), ('z_s', 8.557, 0.002, 'GSPC'),
       ('G', 9.2921, 0.003, 'Gaia DR3'), ('G_BP', 10.0158, 0.003, 'Gaia DR3'), ('G_RP', 8.4654, 0.004, 'Gaia DR3'),
       ('J', 7.334, 0.020, '2MASS'), ('H', 6.672, 0.036, '2MASS'), ('Ks', 6.484, 0.018, '2MASS'),
       ('W1', 6.437, 0.082, 'AllWISE (sat.)'), ('W2', 6.449, 0.025, 'AllWISE (sat.)'), ('W3', 6.384, 0.015, 'AllWISE'), ('W4', 6.364, 0.057, 'AllWISE')]
FLOOR = {'W1': 0.10, 'W2': 0.10, 'J': 0.03, 'H': 0.03, 'Ks': 0.03, 'W3': 0.03, 'W4': 0.05}
bands = [o[0] for o in OBS]
m_obs = np.array([o[1] for o in OBS])
sig = np.array([np.hypot(o[2], FLOOR.get(o[0], 0.025)) for o in OBS])   # 0.025 mag floor: passband/zero-point systematics

fm, inc = 0.6618, 87.73
PLX, SPLX = 1.2276, 0.0128          # bias-corrected parallax (tentative_parallax_bias = -0.0639 mas)
mu0 = 5 * np.log10(100 / PLX); smu = np.hypot(5 / np.log(10) * SPLX / PLX, 0.035)   # +0.035 mag for bias uncertainty (~0.02 mas)
M2_of = lambda m1: brentq(lambda m2: (m2 * np.sin(np.radians(inc)))**3 / (m1 + m2)**2 - fm, 0.1, 20)
Q_IN = 0.95
AV = np.arange(0.3, 1.31, 0.01)
MU = mu0 + np.linspace(-3, 3, 25) * smu
S = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])


def flux(star, av):  # (n_av, n_band) fluxes for one star, extinction per star (SED dependent)
    return 10**(-0.4 * (np.array([star[b] for b in bands])[None] + av[:, None] * np.array([star['k' + b] for b in bands])[None]))


if __name__ == '__main__':
    rows = []
    for la in sorted(set(np.round(I['logAge'], 3))):
        sel = np.where(np.isclose(I['logAge'], la, atol=1e-3) & (I['label'] >= 2) & (I['label'] <= 7) & (I['Teff'] > 4100) & (I['Teff'] < 5000))[0]
        for j in sel:
            g = {k: v[j] for k, v in I.items()}
            m2 = M2_of(g['Mass'])
            a, b = iso.ms_star(I, la, m2 / (1 + Q_IN)), iso.ms_star(I, la, m2 * Q_IN / (1 + Q_IN))
            if a is None or b is None:
                continue
            Fg = flux(g, AV)
            Fd = flux(a, AV) + flux(b, AV)
            mod = -2.5 * np.log10(Fg[None] + S[:, None, None] * Fd[None])          # (S, AV, band)
            r = m_obs[None, None, None] - mod[None] - MU[:, None, None, None]        # (MU, S, AV, band)
            chi = np.sum((r / sig)**2, -1) + ((MU - mu0) / smu)[:, None, None]**2
            k = np.unravel_index(np.argmin(chi), chi.shape)
            chi_s = chi.min(axis=(0, 2))                                            # profile over S
            rows.append(dict(la=la, j=j, M1=g['Mass'], Teff=g['Teff'], logg=g['logg'], R1=g['Rad'], lab=g['label'], M2=m2,
                             Ma=m2 / (1 + Q_IN), Ta=a['Teff'], Ra=a['Rad'], Tb=b['Teff'], Rb=b['Rad'], chi_s=chi_s, chi=chi.min(),
                             av=AV[k[2]], mu=MU[k[0]], s_best=S[k[1]],
                             frac={bb: (Fd[k[2], i] / (Fg[k[2], i] + Fd[k[2], i])) for i, bb in enumerate(bands)}))
    chis = np.array([r['chi'] for r in rows]); best = rows[int(np.argmin(chis))]
    print(f'{len(rows)} giant models; best chi2 = {best["chi"]:.1f} for {len(bands)} points')
    chi1 = np.array([r['chi_s'][S == 1][0] for r in rows]); chi0 = np.array([r['chi_s'][S == 0][0] for r in rows])
    print(f'min chi2 giant alone (s=0): {chi0.min():.1f}   giant + isochrone pair (s=1): {chi1.min():.1f}')
    prof = np.array([r['chi_s'] for r in rows]).min(0)
    print('profile chi2 vs dwarf-flux scale s:', dict(zip(S, np.round(prof - prof.min(), 2))))
    # accepted models: delta chi2 < 4 with s = 1 (physical pair)
    acc = [r for r, c in zip(rows, chi1) if c < chi1.min() + 4]
    print(f'\n{len(acc)} models within dchi2<4 at s=1:')
    for key in ('la', 'M1', 'Teff', 'logg', 'R1', 'M2', 'Ma', 'Ta', 'Ra', 'Tb', 'Rb', 'av', 'mu'):
        v = np.array([r[key] for r in acc]); print(f'  {key:5s}: {v.min():.3f} - {v.max():.3f}  (best {[r for r in acc if r["chi_s"][S==1][0]==chi1.min()][0][key]:.3f})')
    bs = [r for r in acc if r['chi_s'][S == 1][0] == chi1.min()][0]
    print('\nresiduals of best s=1 model (obs - model, mag) and dwarf flux fraction per band:')
    Fg = flux({k: v[bs['j']] for k, v in I.items()}, np.array([bs['av']]))[0]
    uniq = []
    for i, (b, m, e, src) in enumerate(OBS):
        print(f'  {b:5s} {src:24s} {m:7.3f} +- {sig[i]:.3f}   frac_dwarfs = {bs["frac"][b]*100:5.2f} %')
    for b in ('U', 'B', 'V', 'G_BP', 'G', 'TESS', 'G_RP', 'I', 'J', 'Ks'):
        if b not in bands:
            bands_ = bands
        fr = []
        for r in acc:
            g = {k: v[r['j']] for k, v in I.items()}
            a, bb = iso.ms_star(I, r['la'], r['M2'] / (1 + Q_IN)), iso.ms_star(I, r['la'], r['M2'] * Q_IN / (1 + Q_IN))
            Ag, Ad = g[b] + r['av'] * g['k' + b], -2.5 * np.log10(10**(-0.4 * (a[b] + r['av'] * a['k' + b])) + 10**(-0.4 * (bb[b] + r['av'] * bb['k' + b])))
            fr.append(1 / (1 + 10**(-0.4 * (Ag - Ad))))
        fr = np.array(fr) * 100
        print(f'  pair flux fraction {b:5s}: {np.median(fr):.2f} % (range {fr.min():.2f}-{fr.max():.2f})')
