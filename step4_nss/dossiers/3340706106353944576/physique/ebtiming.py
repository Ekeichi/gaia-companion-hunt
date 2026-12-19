"""Per-sector eclipse phase of the EB model (after LTTE correction): checks that folding does not smear the eclipses."""
import numpy as np
from scipy.optimize import minimize_scalar
import lc, ebfit

secs = lc.load()
p = [0.7877, 0.2677, 0.2151, 70.83, 0.6607, 0.0501, 0.0023, -0.0003]   # free-fit solution (shape template only)
for k, (t, f) in secs.items():
    tc = t + lc.A_LTTE * lc.z1c(t)
    for half, m in (('a', tc < np.median(tc)), ('b', tc >= np.median(tc))):
        ph = np.mod(tc[m] - lc.T0, lc.P) / lc.P
        chi = lambda d: np.sum((ebfit.model(ph, p[0] + d, *p[1:]) - f[m])**2)
        r = minimize_scalar(chi, bounds=(-0.02, 0.02), method='bounded')
        dd = np.linspace(r.x - 0.004, r.x + 0.004, 41); c = np.array([chi(x) for x in dd])
        A, B, _ = np.polyfit(dd, c, 2); s2 = r.fun / (m.sum() - 1)
        print(f'{k}{half}: BTJD {np.median(tc[m]):7.1f}  shift = {r.x*lc.P*1440:+6.2f} +- {np.sqrt(s2/A)*lc.P*1440:4.2f} min')
