"""Compare LAMOST LRS radial velocities (2016, 2023) with the Gaia DR4 / DR3 SB1 orbits of the giant."""
import numpy as np
from scipy.optimize import brentq

def rv(jd, P, Tp, e, w_deg, K, V0):
    M = 2 * np.pi * (((jd - Tp) / P) % 1.0)
    E = brentq(lambda E: E - e * np.sin(E) - M, 0, 2 * np.pi)
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    w = np.radians(w_deg)
    return V0 + K * (np.cos(nu + w) + e * np.cos(w))

orbits = {  # Tp in JD: DR4 relative to J2017.5 (2457936.875), DR3 relative to J2016.0 (2457389.0)
    'DR4 AstroSpectroSB1': (857.4602, 2457936.875 - 307.6639, 0.29032, 322.6313, 20.3934, 32.8014),
    'DR3 SB1': (857.1073, 2457389.0 + 238.8035, 0.28929, 321.7346, 20.2316, 32.7746),
}
# LAMOST LRS epochs (V/162 DR11, Obs.Date; LAMOST observes ~UT 12-20h, so JD fraction ~0.1 +- 0.2 d, negligible at P=857 d)
lamost = [('2016-02-20', 2457439.1, 15.09), ('2023-02-22', 2459998.1, 13.91)]
assert abs(rv(2457627.8, *orbits['DR3 SB1'][:1], 2457627.8, 0.0, 0.0, 10.0, 0.0) - 10.0) < 1e-9  # e=0,w=0 at Tp -> V0+K
for name, o in orbits.items():
    print(name)
    for d, jd, v in lamost:
        p = rv(jd, *o)
        phase = ((jd - o[1]) / o[0]) % 1
        print(f'  {d}: phase {phase:.3f}  predicted {p:6.2f} km/s  LAMOST {v:6.2f}  LAMOST-pred {v - p:+6.2f}')
    print(f'  RV range of orbit: {o[5] - o[4] * (1 - o[2]*np.cos(np.radians(o[3]))):.1f} .. {o[5] + o[4] * (1 + o[2]*np.cos(np.radians(o[3]))):.1f} km/s')

# Survey of Surveys (Tsantaki+2022, J/A+A/659/A95) recalibrates the 2016 LAMOST RV to 19.937 km/s, i.e. offset +4.85 km/s.
off = 19.937 - 15.09
for d, jd, v in lamost:
    p = rv(jd, *orbits['DR4 AstroSpectroSB1'])
    print(f'{d}: LAMOST+{off:.2f} = {v + off:6.2f}  vs DR4 orbit {p:6.2f}  -> residual {v + off - p:+.2f} km/s')
