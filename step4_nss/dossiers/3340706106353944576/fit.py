"""M1 of the giant from PARSEC isochrones (Teff, M_G0, [M/H]), then M2 and the hidden-star test."""
import numpy as np
from scipy.optimize import brentq

D = np.genfromtxt('parsec.dat', comments='#')
Z, MH, LA, MINI, IMF, MASS, LOGL, LOGT, LOGG, LAB = (D[:, i] for i in range(10))
G, BP, RP = D[:, -3], D[:, -2], D[:, -1]

# observables
Gapp, AG, sAG = 9.3148, 0.531, 0.10
plx_raw, splx, bias = 1.16368, 0.01285, -0.0639
TEFF, sT = 4500., 100.
MHobs, sMH = -0.08, 0.10
a0, sa0 = 1.80021, 0.01071
P, K, sK, e, inc = 857.4602, 20.3934, 0.2372, 0.29032, 87.7301
a1 = K * P * 86400 * np.sqrt(1 - e**2) / (2 * np.pi * np.sin(np.radians(inc))) / 1.495978707e8  # AU
f = a1**3 / (P / 365.25)**2
print(f'a1={a1:.4f} AU  f={f:.4f} Msun')

age = 10**LA
# prior: Kroupa IMF (d int_IMF along each isochrone) x uniform linear age (dt = t ln10 dlogt)
w = np.zeros_like(MASS)
for key in set(zip(MH, LA)):
    m = (MH == key[0]) & (LA == key[1])
    idx = np.where(m)[0]
    w[idx[1:]] = np.diff(IMF[idx]).clip(0)
w *= age * np.log(10) * 0.025


def post(plx, extra=None):
    MG0 = Gapp - 5 * np.log10(100 / plx) - AG
    sMG = np.hypot(sAG, 5 / np.log(10) * splx / plx)
    chi2 = ((10**LOGT - TEFF) / sT)**2 + ((G - MG0) / sMG)**2 + ((MH - MHobs) / sMH)**2
    if extra is not None:
        chi2 = chi2 + extra
    p = w * np.exp(-0.5 * chi2)
    p[LAB >= 8] = 0  # no TP-AGB
    return MG0, p / p.sum()


def q(x, p, qs=(0.16, 0.5, 0.84)):
    o = np.argsort(x); c = np.cumsum(p[o])
    return [x[o][np.searchsorted(c, qq)] for qq in qs]


names = {1: 'MS', 2: 'SGB', 3: 'RGB', 4: 'CHeB(start)', 5: 'CHeB(blue)', 6: 'CHeB(red)', 7: 'EAGB'}
for tag, plx in [('raw', plx_raw), ('bias-corr', plx_raw - bias)]:
    MG0, p = post(plx)
    print(f'\n== parallax {tag} = {plx:.4f} mas  M_G0 = {MG0:.3f}')
    print('  M1 (current) 16/50/84 :', np.round(q(MASS, p), 2), '  2.5/97.5:', np.round(q(MASS, p, (0.025, 0.975)), 2))
    print('  logg 16/50/84         :', np.round(q(LOGG, p), 2), '  logL:', np.round(q(LOGL, p), 2), '  age Gyr:', np.round(np.array(q(age, p)) / 1e9, 2))
    for l in sorted(set(LAB)):
        s = p[LAB == l].sum()
        if s > 0.005:
            print(f'   stage {names.get(int(l), l)}: {s:.2f}  M1 median {q(MASS[LAB == l], p[LAB == l] / s)[1]:.2f}')
    # with spectroscopic logg (GSP-Spec ANN 2.19 / calib 1.52 / raw 1.72), sigma 0.3 dex
    for lg in (1.52, 1.72, 1.91, 2.19):
        _, p2 = post(plx, ((LOGG - lg) / 0.3)**2)
        print(f'  + logg={lg}+-0.3 -> M1 16/50/84 = {np.round(q(MASS, p2), 2)}')

# L and R from parallax; mass implied by logg
for tag, plx in [('raw', plx_raw), ('corr', plx_raw - bias)]:
    MG0 = Gapp - 5 * np.log10(100 / plx) - AG
    L = 10**(-0.4 * (MG0 - 0.163 - 4.74))  # BC_G = -0.163 (FLAME)
    R = np.sqrt(L) / (TEFF / 5772)**2
    print(f'\n{tag}: L={L:.0f} Lsun R={R:.1f} Rsun; M(logg)=', {lg: round(10**(lg - 4.438) * R**2, 2) for lg in (1.52, 1.72, 1.91, 2.19)})


# --- M2 and hidden-star test --------------------------------------------------
def m2_of(m1):
    return brentq(lambda m2: m2**3 / (m1 + m2)**2 - f, 0.01, 100)


def mg_ms(m, logage, mh=-0.1):
    """M_G of a star of initial mass m on the isochrone (nan if already evolved off past EAGB)."""
    s = (np.isclose(LA, logage)) & (np.isclose(MH, mh)) & (LAB <= 7)
    if m > MINI[s].max():
        return np.nan
    return np.interp(m, MINI[s], G[s])


def rho_exp(m1, m2, mg_giant, mg_comp):
    beta = 1 / (1 + 10**(-0.4 * (mg_giant - mg_comp)))
    return 1 - beta / (m2 / (m1 + m2))


sig_rho = 0.0172
print()
for m1 in (1.2, 1.42, 1.73, 2.05, 2.5, 2.76, 3.5, 5.32):
    m2 = m2_of(m1)
    # age of a giant of mass m1: take the isochrone whose RGB/CHeB mass is m1 (approx: max MINI on isochrone ~ m1)
    cand = sorted(set(LA[np.isclose(MH, -0.1)]))
    la = min(cand, key=lambda la_: abs(MINI[np.isclose(LA, la_) & np.isclose(MH, -0.1) & (LAB <= 7)].max() - m1))
    for tag, plx in [('raw', plx_raw), ('corr', plx_raw - bias)]:
        mgg = Gapp - 5 * np.log10(100 / plx) - AG
        rho_m = a0 / plx / a1
        r1 = rho_exp(m1, m2, mgg, mg_ms(m2, la))
        r2 = rho_exp(m1, m2, mgg, -2.5 * np.log10(2 * 10**(-0.4 * mg_ms(m2 / 2, la))))
        print(f'M1={m1:4.2f} M2={m2:4.2f} logt={la:.3f} [{tag:4s}] rho_meas={rho_m:.3f}  '
              f'single: MG={mg_ms(m2, la):5.2f} rho={r1:.3f} ({(rho_m - r1) / sig_rho:5.1f}sig)  '
              f'pair: MG_each={mg_ms(m2 / 2, la):5.2f} rho={r2:.3f} ({(rho_m - r2) / sig_rho:5.1f}sig)')
