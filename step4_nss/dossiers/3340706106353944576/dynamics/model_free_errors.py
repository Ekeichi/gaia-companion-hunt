"""Model comparison with per-sector error inflation that assumes no model: each sector's factor comes
from the scatter about a linear ephemeris fitted to that sector alone (ltte_fit.py calibrates it on
the light-time model instead). Prints chi2, BIC and A for the linear, quadratic and light-time models."""
import numpy as np
from ltte_fit import bic, fit, select

d = select()
err = d.err.values.copy()
for s in d.sector.unique():
    m = (d.sector == s).values
    _, _, c, dof = fit(d[m].reset_index(drop=True), 'lin', err[m])
    err[m] *= max(1.0, np.sqrt(c / dof))
    print(f'{s}: {m.sum()} eclipses, inflation x{max(1.0, np.sqrt(c / dof)):.2f}')

res = {}
for kind, k in (('lin', 3), ('quad', 4), ('ltte', 4)):
    p, e, c, dof = fit(d, kind, err)
    res[kind] = (c, bic(c, k, len(d)))
    print(f'{kind:5s} chi2 = {c:7.1f} for {dof} dof  BIC = {res[kind][1]:.1f}' + (f'  A = {p[3]:.3f} +- {e[3]:.3f}' if kind == 'ltte' else ''))
print(f"dBIC(quad - ltte) = {res['quad'][1] - res['ltte'][1]:.1f}")
