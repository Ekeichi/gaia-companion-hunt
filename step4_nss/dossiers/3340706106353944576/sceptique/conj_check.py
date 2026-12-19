"""Independent check of the S98 conjunction (giant in front of the EB) from the Gaia DR4 elements alone, plus chord
duration, with Monte Carlo over independent Gaia errors (no correlations) and A = 0.845 +- 0.03, R1 = 22.3 +- 1.5 Rsun."""
import sys
import numpy as np
sys.path.insert(0, '../dynamique')
from common import G, true_anom, z1_days
rng = np.random.default_rng(3); N = 20000
P = rng.normal(G['P'], G['sP'], N); Tp = rng.normal(G['Tp'], G['sTp'], N); e = rng.normal(G['e'], G['se'], N)
w = rng.normal(G['w'], G['sw'], N); inc = rng.normal(G['i'], G['si'], N); K1 = rng.normal(G['K1'], G['sK1'], N)
A = rng.normal(0.845, 0.03, N); R1 = rng.normal(22.3, 1.5, N)
nu_c = np.radians(270.0 - w)                                      # giant nearest to us: nu + w = 270 deg
E = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu_c / 2)); M = E - e * np.sin(E)
tc = Tp + P * (M % (2 * np.pi)) / (2 * np.pi); tc = tc + P * np.round((3990 - tc) / P)
a1 = K1 * P * 86400 * np.sqrt(1 - e**2) / (2 * np.pi * np.sin(np.radians(inc))) / 6.957e5   # Rsun
a = a1 * (1 + A)                                                  # relative orbit: a2 = A a1 (z2 = -A z1)
r = a * (1 - e**2) / (1 + e * np.cos(nu_c)); b = r * np.cos(np.radians(inc))
Mtot = (a / 215.032)**3 / (P / 365.25)**2
v = 2 * np.pi * a * (1 + e * np.cos(nu_c)) / (P * np.sqrt(1 - e**2))   # transverse speed Rsun/d (h/r)
dur = 2 * np.sqrt(np.clip(R1**2 - b**2, 0, None)) / v
q = lambda x: '%.2f [%.2f, %.2f]' % tuple(np.percentile(x, [50, 16, 84]))
print('t_conj BTJD', q(tc), '| b Rsun', q(b), '| v Rsun/d', q(v), '| Mtot', q(Mtot))
print('P(b<R1) = %.2f ; central-chord duration (b<R1) d: %s' % (np.mean(b < R1), q(dur[b < R1])))
print('P(t_conj within 3990.7-3995.0 +- half duration overlap) ~ P(|tc-3993|<3) = %.2f' % np.mean(np.abs(tc - 3993) < 3))
