"""Dynamics of the triple: separations, Mardling-Aarseth stability, Roche lobe of the giant, ZLK vs. short-range precession,
dynamical ETVs, nodal precession, outer conjunctions (occultation of the EB by the giant / transit of the EB over the giant)
with Monte-Carlo dates, and RV signatures of the inner pair. Units: Msun, Rsun, days."""
import numpy as np
from scipy.optimize import brentq

G, MSUN, RSUN, AU, DAY, C = 6.674e-11, 1.989e30, 6.957e8, 1.496e11, 86400., 2.998e8
P_out, sP = 857.4602, 0.8831
e, se = 0.290324, 0.0037
w, sw = 322.6313, 0.8895                           # arg. of periastron of the giant (deg)
inc, sinc = 87.7301, 0.3489
tp0, stp = 2455197.5 + 2739.375 - 307.6639, 1.6507  # BJD of periastron
fm = 0.6618
P_in = 1.1857112
kep_a = lambda M, P: (G * M * MSUN * (P * DAY)**2 / (4 * np.pi**2))**(1 / 3) / RSUN
m2_of = lambda m1, i=inc: brentq(lambda m2: (m2 * np.sin(np.radians(i)))**3 / (m1 + m2)**2 - fm, 0.1, 20)
qroche = lambda q: 0.49 * q**(2 / 3) / (0.6 * q**(2 / 3) + np.log(1 + q**(1 / 3)))   # Eggleton 1983, r_L/a for star of mass ratio q=M/M_other

print('M1   M2   a_out[AU] a_in[Rsun] a_out/a_in  MA crit   peri[Rsun] R_L,giant(peri)  t_ZLK[yr]  U_GR,in[yr]  P_nodal[yr]  ETV_dyn[s]  LTTE_EB[min]')
for m1 in (1.8, 2.06, 2.3):
    m2 = m2_of(m1); mt = m1 + m2
    ao, ai = kep_a(mt, P_out), kep_a(m2, P_in)
    qout = m1 / m2
    ma = 2.8 * (1 + qout)**0.4 * (1 + e)**0.4 * (1 - e)**(-1.2)   # Mardling & Aarseth 2001 (coplanar, worst case)
    peri = ao * (1 - e)
    rl = qroche(m1 / m2) * peri
    t_zlk = 2 / (3 * np.pi) * (P_out**2 / P_in) * (mt / m1) * (1 - e**2)**1.5 / 365.25   # Kiseleva+98 ZLK timescale
    U_gr = P_in / (3 * G * m2 * MSUN / (C**2 * ai * RSUN)) / 365.25       # GR apsidal period of the inner orbit
    P_nod = 4 / 3 * (P_out**2 / P_in) * (mt / m1) * (1 - e**2)**1.5 / 365.25   # nodal precession (cos i_m = 1)
    etv = (1 / (2 * np.pi)) * (m1 / mt) * (P_in**2 / P_out) * (1 - e**2)**-1.5 * DAY   # Borkovits+16 amplitude scale
    a2 = ao * RSUN * m1 / mt
    lt = a2 * np.sin(np.radians(inc)) / C / 60
    print(f'{m1:4.2f} {m2:4.2f} {ao/215.032:8.3f} {ai:9.2f} {ao/ai:10.1f} {ma:8.2f} {peri:10.0f} {rl:14.0f} {t_zlk:10.0f} {U_gr:11.0f} {P_nod:11.0f} {etv:10.1f} {lt:12.1f}')

# tidal + rotational apsidal precession of the inner orbit (Sterne 1939, e=0, synchronous rotation): sets the ZLK quench
m2 = 2.45; ai = kep_a(m2, P_in)
for (Ma, Mb, Ra, Rb, k2) in ((1.40, 1.05, 1.6, 1.0, 0.004), (1.17, 1.17, 1.17, 1.17, 0.004)):
    ra, rb = Ra / ai, Rb / ai
    rate = k2 * ra**5 * (15 * Mb / Ma + 1 + Mb / Ma) + k2 * rb**5 * (15 * Ma / Mb + 1 + Ma / Mb)   # d(omega)/d(mean anomaly)
    print(f'inner apsidal period from tides+rotation (Ma={Ma}, Mb={Mb}, k2={k2}): U ~ {P_in/rate/365.25:.0f} yr  -> ZLK quenched if U << t_ZLK')

# --- outer conjunctions: Monte Carlo over orbital elements (independent Gaussian errors; Gaia correlations ignored)
rng = np.random.default_rng(0)
N = 20000
Ps, es, ws, incs, tps = (rng.normal(P_out, sP, N), rng.normal(e, se, N), np.radians(rng.normal(w, sw, N)),
                         np.radians(rng.normal(inc, sinc, N)), rng.normal(tp0, stp, N))
M1s = rng.normal(2.06, 0.2, N); M2s = np.array([m2_of(m, np.degrees(i)) for m, i in zip(M1s[:2000], incs[:2000])])
M1s, Ps, es, ws, incs, tps = M1s[:2000], Ps[:2000], es[:2000], ws[:2000], incs[:2000], tps[:2000]
ao = kep_a(M1s + M2s, Ps)
R1s = rng.normal(22.5, 1.5, 2000)
def conj(nu):
    E = 2 * np.arctan(np.sqrt((1 - es) / (1 + es)) * np.tan(nu / 2))
    M = E - es * np.sin(E)
    t = tps + np.mod(M, 2 * np.pi) / (2 * np.pi) * Ps
    r = ao * (1 - es**2) / (1 + es * np.cos(nu))
    b = r * np.abs(np.cos(incs))
    vt = np.sqrt(G * (M1s + M2s) * MSUN / (ao * RSUN * (1 - es**2))) * (1 + es * np.cos(nu)) * DAY / RSUN   # Rsun/day
    return t, r, b, vt
for name, nu in (('OCCULTATION of the EB by the giant (w+nu=270)', np.radians(270) - ws), ('TRANSIT of the EB across the giant (w+nu=90)', np.radians(90) - ws)):
    t, r, b, vt = conj(np.mod(nu, 2 * np.pi))
    Rstar = 1.3
    chord = 2 * np.sqrt(np.clip((R1s + Rstar)**2 - b**2, 0, None))
    hit = b < R1s + Rstar
    print(f'\n{name}:')
    print(f'   r = {np.median(r):.0f} Rsun, impact b = {np.median(b):.1f} [{np.percentile(b,16):.1f}-{np.percentile(b,84):.1f}] Rsun, R1 = 22.5+-1.5; '
          f'P(event) = {hit.mean():.2f};  v_sky = {np.median(vt):.1f} Rsun/d ({np.median(vt)*RSUN/DAY/1e3:.0f} km/s)')
    print(f'   duration (1st-4th contact, if it occurs) = {np.median(chord[hit]/vt[hit]):.1f} [{np.percentile(chord[hit]/vt[hit],16):.1f}-{np.percentile(chord[hit]/vt[hit],84):.1f}] d; '
          f'one-star ingress/egress ~ {np.median(2*Rstar/vt):.2f} d, whole inner orbit (2 a_in) ~ {np.median(2*kep_a(M2s,P_in)/vt):.1f} d')
    for k in range(-1, 4):
        tk = t + k * Ps
        print(f'   cycle {k:+d}: BJD {np.median(tk):.1f} +- {np.std(tk):.1f}  (BTJD {np.median(tk)-2457000:.1f})')
# depth of a transit of the two dwarfs over the giant (if it happens): blocked giant light
for Ra, Rb, fT in ((1.6, 1.0, 0.022), (1.16, 1.10, 0.015)):
    print(f'transit depth (Ra={Ra}, Rb={Rb}, binary fraction {fT}): ~{(1-fT)*(Ra**2+Rb**2)/22.5**2*1e6:.0f} ppm x limb-darkening factor (0.5-1.2)')

# --- RV signatures of the inner pair
print('\nRV of the inner pair: K_a, K_b (km/s) and v_sync sin i; gamma of the pair vs the giant')
for Ma, Mb, Ra, Rb, i_in in ((1.40, 1.05, 1.65, 1.0, 80), (1.17, 1.17, 1.17, 1.17, 83), (1.25, 1.05, 1.35, 1.0, 82)):
    a = kep_a(Ma + Mb, P_in) * RSUN
    vrel = 2 * np.pi * a / (P_in * DAY) * np.sin(np.radians(i_in)) / 1e3
    print(f'   Ma={Ma} Mb={Mb}: K_a = {vrel*Mb/(Ma+Mb):.0f}, K_b = {vrel*Ma/(Ma+Mb):.0f} km/s; v sin i = {2*np.pi*Ra*RSUN/(P_in*DAY)/1e3*np.sin(np.radians(i_in)):.0f} / '
          f'{2*np.pi*Rb*RSUN/(P_in*DAY)/1e3*np.sin(np.radians(i_in)):.0f} km/s')
K1 = 20.3934
for q in (0.80, 0.88, 0.96):
    print(f'   M1/M2 = {q}: systemic velocity of the pair swings by +-{K1*q:.1f} km/s (anti-phase with the giant, K1 = {K1})')
