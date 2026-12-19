"""chi2 map of the EB model over radius ratio k = r_b/r_a and dilution f_T (r_sum, i, J, ellipsoidal, reflection free).
Star a = the one eclipsed at primary (hotter per unit area); J = S_b/S_a."""
import numpy as np
from scipy.optimize import least_squares
import lc, ebfit

ph, fb, eb, _ = lc.fold(lc.load(), nb=300)
eb = np.hypot(eb, 30e-6)
ph0 = ph[np.argmin(fb)]
G, RSUN, MSUN, DAY = 6.674e-11, 6.957e8, 1.989e30, 86400.
a_of = lambda M: (G * M * MSUN * (lc.P * DAY)**2 / (4 * np.pi**2))**(1 / 3) / RSUN
print(f'a(M_in=2.0/2.3/2.6) = {a_of(2.0):.2f}/{a_of(2.3):.2f}/{a_of(2.6):.2f} Rsun')
rows = []
for fT in (0.0145, 0.019, 0.026, 0.04):
    for k in (0.6, 0.75, 0.9, 1.0, 1.15, 1.4, 1.8):
        best = None
        for inc0 in (72, 80, 86, 89.5):
            for rs0 in (0.36, 0.42, 0.5):
                fun = lambda q: (ebfit.model(ph, q[0], q[1] / (1 + k), q[1] * k / (1 + k), q[2], q[3], fT, q[4], q[5]) - fb) / eb
                r = least_squares(fun, [ph0, rs0, inc0, 0.7, 0.01, 0], bounds=([ph0 - .01, 0.15, 55, 0.2, -0.3, -0.3], [ph0 + .01, 0.8, 90, 1.5, 0.3, 0.3]))
                if best is None or r.cost < best.cost:
                    best = r
        q = best.x
        full = ebfit.model(np.linspace(0, 1, 2000, endpoint=False), q[0], q[1] / (1 + k), q[1] * k / (1 + k), q[2], q[3], 1.0, 0, 0)
        oot = full.max()
        d1 = oot - ebfit.model(np.array([0.0]) + 0, 0, 1, 1, 90, 1, 1, 0, 0)[0] if False else None
        x = np.linspace(0, 1, 2000, endpoint=False)
        dep1 = oot - full[np.argmin(np.abs(((x - q[0] + 0.5) % 1) - 0.5))]
        dep2 = oot - full[np.argmin(np.abs(((x - q[0]) % 1) - 0.5))]
        rows.append((fT, k, 2 * best.cost, *q))
        print(f'f_T={fT:.4f} k={k:4.2f}: chi2={2*best.cost:6.1f}  r_sum={q[1]:.3f} (R_a+R_b={q[1]*a_of(2.3):.2f} Rsun @M=2.3) i={q[2]:5.1f} '
              f'J={q[3]:.3f}  A_ell(undil)={q[4]*100:.2f}%  undiluted depths {dep1*100:4.1f}%/{dep2*100:4.1f}%')
