"""Physical EB model: both dwarfs taken from one PARSEC isochrone (age, M_a, q = M_b/M_a) -> R_a, R_b, TESS surface-brightness
ratio J; a from Kepler. Free: i, f_T (binary's TESS light fraction), ellipsoidal, reflection, phase. Also checks the giant:
which isochrone age gives an evolved star of the giant's mass, and what f_T a pair of that age predicts (SED)."""
import numpy as np
from scipy.optimize import least_squares
import lc, ebfit, iso

I = iso.load()
ph, fb, eb, _ = lc.fold(lc.load(), nb=300)
eb = np.hypot(eb, 30e-6)
ph0 = ph[np.argmin(fb)]
G, RSUN, MSUN, DAY = 6.674e-11, 6.957e8, 1.989e30, 86400.
a_of = lambda M: (G * M * MSUN * (lc.P * DAY)**2 / (4 * np.pi**2))**(1 / 3) / RSUN
CHI_FREE = 235.9
rows = []
for la in (9.0, 9.05, 9.1, 9.15, 9.2, 9.25, 9.3, 9.35, 9.4):
    for Ma in np.arange(1.05, 1.86, 0.05):
        for q in np.arange(0.55, 1.001, 0.05):
            A, B = iso.ms_star(I, la, Ma), iso.ms_star(I, la, Ma * q)
            if A is None or B is None or A['label'] > 2.5:
                continue
            a = a_of(Ma * (1 + q)); ra, rb = A['Rad'] / a, B['Rad'] / a
            J = 10**(-0.4 * (B['TESS'] - A['TESS'])) / (rb / ra)**2
            fun = lambda x: (ebfit.model(ph, x[0], ra, rb, x[1], J, x[2], x[3], x[4]) - fb) / eb
            best = None
            for i0 in (78, 86):
                r = least_squares(fun, [ph0, i0, 0.018, 0.008, 0], bounds=([ph0 - .01, 55, 0.002, -0.3, -0.3], [ph0 + .01, 90, 0.5, 0.3, 0.3]))
                if best is None or r.cost < best.cost:
                    best = r
            x = best.x
            rows.append(dict(la=la, Ma=Ma, q=q, laba=A['label'], Mb=Ma * q, Ra=A['Rad'], Rb=B['Rad'], Ta=A['Teff'], Tb=B['Teff'], a=a, J=J,
                             inc=x[1], fT=x[2], aell=x[3], chi=2 * best.cost))
chi = np.array([r['chi'] for r in rows])
print(f'{len(rows)} physical pairs; best chi2 = {chi.min():.1f} (free geometric fit: {CHI_FREE})')
for r in sorted(rows, key=lambda r: r['chi'])[:12]:
    print(f"  logt={r['la']:.2f} Ma={r['Ma']:.2f} Mb={r['Mb']:.2f} (M_in={r['Ma']+r['Mb']:.2f}) Ra={r['Ra']:.2f} Rb={r['Rb']:.2f} "
          f"Ta={r['Ta']:.0f} Tb={r['Tb']:.0f} J={r['J']:.3f} a={r['a']:.2f}: chi2={r['chi']:.1f} i={r['inc']:.1f} f_T={r['fT']*100:.2f}% A_ell={r['aell']*100:.2f}%")
ok = [r for r in rows if r['chi'] < chi.min() + 9]
print(f'\n{len(ok)} pairs with dchi2<9 (3 sigma, 1 param):')
for k in ('la', 'Ma', 'Mb', 'Ra', 'Rb', 'Ta', 'Tb', 'inc', 'fT'):
    v = np.array([r[k] for r in ok]); print(f'   {k:4s}: {v.min():.3f} - {v.max():.3f}')
v = np.array([r['Ma'] + r['Mb'] for r in ok]); print(f'   M_in: {v.min():.2f} - {v.max():.2f}')
print('\nbest chi2 per inner-binary total mass (any age, any q):')
for m in np.round(np.arange(1.9, 3.05, 0.1), 2):
    s = [r for r in rows if abs(r['Ma'] + r['Mb'] - m) < 0.05]
    if s:
        b = min(s, key=lambda r: r['chi']); print(f"   M_in={m:.1f}: chi2={b['chi']:.1f} (logt {b['la']}, Ma {b['Ma']:.2f}, q {b['q']}, f_T {b['fT']*100:.2f}%, i {b['inc']:.1f})")
print('\nbest chi2 per age:')
for la in sorted(set(r['la'] for r in rows)):
    b = min([r for r in rows if r['la'] == la], key=lambda r: r['chi'])
    print(f"   logt={la:.2f} ({10**la/1e9:.2f} Gyr): chi2={b['chi']:.1f} Ma={b['Ma']:.2f} q={b['q']} f_T={b['fT']*100:.2f}%")
# giant mass vs age on the same isochrones: mass of stars on RGB/CHeB/EAGB with Teff 4300-4700 K and logL 2.15-2.45
print('\ngiant on the same isochrone grid (Teff 4300-4700 K, log L 2.15-2.45 Lsun):')
for la in sorted(set(np.round(I['logAge'], 3))):
    s = np.isclose(I['logAge'], la, atol=1e-3) & (I['label'] >= 3) & (I['label'] <= 7) & (I['Teff'] > 4300) & (I['Teff'] < 4700) & (I['logL'] > 2.15) & (I['logL'] < 2.45)
    if s.any():
        print(f'   logt={la:.3f} ({10**la/1e9:.2f} Gyr): M_giant = {I["Mass"][s].min():.2f}-{I["Mass"][s].max():.2f}, stages {sorted(set(I["label"][s].astype(int)))}')

# --- joint coherence: giant mass at each age (isochrone box above), M2 from f(M), LTTE ratio M1/M2 = 0.88 +- 0.08
from scipy.optimize import brentq
fm, sini = 0.6618, np.sin(np.radians(87.73))
m2_of = lambda m1: brentq(lambda m2: (m2 * sini)**3 / (m1 + m2)**2 - fm, 0.1, 20)
gm = {}
for la in sorted(set(r['la'] for r in rows)):
    s = np.isclose(I['logAge'], la, atol=1e-3) & (I['label'] >= 3) & (I['label'] <= 7) & (I['Teff'] > 4300) & (I['Teff'] < 4700) & (I['logL'] > 2.15) & (I['logL'] < 2.45)
    gm[la] = (I['Mass'][s].min() + I['Mass'][s].max()) / 2
for r in rows:
    m1 = gm[r['la']]; m2 = m2_of(m1); min_ = r['Ma'] + r['Mb']
    r['M1'], r['M2fm'] = m1, m2
    r['chi_j'] = r['chi'] + ((min_ - m2) / 0.05)**2 + ((m1 / min_ - 0.88) / 0.08)**2
cj = np.array([r['chi_j'] for r in rows])
print(f'\njoint (LC + same-age giant mass -> f(M) -> M2 +-0.05 + LTTE M1/M2=0.88+-0.08): best {cj.min():.1f}')
for r in sorted(rows, key=lambda r: r['chi_j'])[:10]:
    print(f"  logt={r['la']:.2f} M1={r['M1']:.2f} M2(fM)={r['M2fm']:.2f} | Ma={r['Ma']:.2f} Mb={r['Mb']:.2f} M_in={r['Ma']+r['Mb']:.2f} Ra={r['Ra']:.2f} Rb={r['Rb']:.2f} "
          f"Ta={r['Ta']:.0f} Tb={r['Tb']:.0f} i={r['inc']:.1f} f_T={r['fT']*100:.2f}% chi2_LC={r['chi']:.1f} chi2_joint={r['chi_j']:.1f}")
