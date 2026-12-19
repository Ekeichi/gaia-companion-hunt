import sys
import numpy as np
import bh3_fitter as B

import os  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'step3_dr4'))
from paths import BH3 as REPO  # noqa: E402
df, _ = B.load_astrometry(f'{REPO}/epochast.dat')
rv = B.load_rv(f'{REPO}/epochrv.dat')

# astro-only optimum from step2b log
P, e, M0 = 4235.860739, 0.728239, 5.926343
d = dict(zip(B.ASTRO_LIN, [4.263867, 2.425168, 1.680807, -28.328417, -155.201442,
                           10.752361, 2.347110, -17.010772, 20.668899]))
a1, inc, Om, w = B.ti_to_elements(d['A'], d['B'], d['F'], d['G'])
a1_au = a1 / d['plx']
K1 = 2*np.pi*a1_au*np.sin(inc)/((P/B.DAY_PER_YR)*np.sqrt(1-e*e))*B.AUYR_TO_KMS
print(f"astro-only: P={P:.2f} e={e:.4f} a1={a1:.4f} i={np.degrees(inc):.3f} "
      f"Om={np.degrees(Om)%360:.3f} w={np.degrees(w)%360:.3f} K1={K1:.3f} km/s")

nu = B.true_anomaly(P, e, M0, rv.t_day.values)
print("\nMJD        t_day     RV_obs   err    cos(w+nu)+e cos w   phase M(deg)")
for i in range(len(rv)):
    trm = np.cos(w + nu[i]) + e*np.cos(w)
    M = (M0 + 2*np.pi*rv.t_day.values[i]/P)
    print(f"{rv.obs_time_tcb.values[i]:.1f} {rv.t_day.values[i]:9.1f} "
          f"{rv.radial_velocity.values[i]:8.2f} {rv.radial_velocity_err.values[i]:5.2f} "
          f"{trm:14.4f}   {np.degrees(M)%360:7.2f}")

trm = np.cos(w + nu) + e*np.cos(w)
for sign, tag in ((+1, '+K(cos(w+nu)+e cos w)'), (-1, '-K(cos(w+nu)+e cos w)')):
    y = sign*K1*trm
    wgt = 1/rv.radial_velocity_err.values**2
    gam = np.sum(wgt*(rv.radial_velocity.values - y))/np.sum(wgt)
    r = rv.radial_velocity.values - gam - y
    print(f"\nsign {tag}: gamma={gam:.2f}  chi2={np.sum((r/rv.radial_velocity_err.values)**2):.1f} "
          f" rms={np.std(r):.2f} km/s")
    print("   residuals:", np.round(r, 1))
