"""By-product check (not the timing agent's full analysis): do my per-sector eclipse times follow the light-time effect
predicted by the Gaia DR4 AstroSpectroSB1 orbit? Fit T(E) = T0 + P E + A * tau(t), tau = -(a1 sin i / c) r/a sin(nu+omega)
(delay of the binary = minus the giant's z scaled by A = M1/M2). Also predicts the conjunction with the giant in front.
usage: ltte_check.py"""
import json, numpy as np
HERE = __file__.rsplit('/', 1)[0]
S = json.load(open(f'{HERE}/ephem.json'))['sectors']
Porb, Tp, e, om, K, inc = 857.4602, -307.6639 + 2457936.875 - 2457000, 0.29032, np.radians(322.6313), 20.3934, np.radians(87.730)
a1sini_au = K * Porb * 86400 * np.sqrt(1 - e**2) / (2 * np.pi) / 1.495978707e8
amp_min = a1sini_au * 499.004784 / 60


def nu(t):
    M = 2 * np.pi * (t - Tp) / Porb
    E = M.copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))


def tau(t):   # giant's z (away from observer) in units of a1 sin i, times -1 => binary delay for A = 1
    v = nu(t)
    return -(1 - e**2) / (1 + e * np.cos(v)) * np.sin(v + om) * amp_min / 1440


assert abs(nu(np.array([Tp]))[0]) < 1e-9
if __name__ == '__main__':
    print(f'T_peri = BTJD {Tp:.2f}; a1 sin i = {a1sini_au:.3f} au -> light time {amp_min:.2f} min')
    for use in [[6, 71, 72, 98], [6, 71, 72, 98, 1751]]:
        s = [r for r in S if r['sector'] in use]
        E_ = np.array([r['E'] for r in s], float); T = np.array([r['Tmin'] for r in s]); w = 1 / np.array([r['err'] for r in s])**2
        for lab, cols in [('no LTTE', [np.ones_like(E_), E_]), ('LTTE, A free', [np.ones_like(E_), E_, tau(T)])]:
            X = np.vstack(cols).T
            cv = np.linalg.inv(X.T @ (X * w[:, None])); b = cv @ X.T @ (w * T)
            r = T - X @ b; chi2 = np.sum(w * r**2)
            extra = f'  A = M1/M2 = {b[2]:.2f} ± {np.sqrt(cv[2,2]):.2f} (formal; x{np.sqrt(chi2/max(len(T)-3,1)):.1f} for chi2)' if len(cols) == 3 else ''
            print(f'sectors {use}: {lab:13s} chi2 = {chi2:7.1f} ({len(T)-len(cols)} dof){extra}')
            print('      residuals [min]: ' + ', '.join(f'S{r_["sector"]} {x*1440:+.2f}' for r_, x in zip(s, r)))
    # conjunction with the giant in front (nu + omega = 270 deg) near TESS S98
    nuc = np.radians(270) - om
    Ec = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nuc / 2)); Mc = Ec - e * np.sin(Ec)
    tc = Tp + Mc / (2 * np.pi) * Porb
    tc += np.round((4000 - tc) / Porb) * Porb
    ncyc = (tc - Tp) / Porb
    print(f'giant-in-front conjunction: BTJD {tc:.1f} ± {np.hypot(ncyc*0.883, 1.65):.1f} d (P and T_peri errors only)')
    for q in [0.80, 0.88, 1.0]:
        a_rel = a1sini_au / np.sin(inc) * (1 + q) * 215.032
        r = a_rel * (1 - e**2) / (1 + e * np.cos(nuc))
        vt = 2 * np.pi * a_rel / Porb * (1 + e * np.cos(nuc)) / np.sqrt(1 - e**2)
        print(f'   M1/M2={q}: a_rel = {a_rel:.0f} Rsun, impact parameter b = {r*np.cos(inc):.1f} ± {r*np.sin(inc)*np.radians(0.349):.1f} Rsun, sky speed {vt:.2f} Rsun/d')
