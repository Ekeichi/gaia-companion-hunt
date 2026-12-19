"""Profile likelihood of an oscillation envelope vs numax, on reductions that keep low-frequency power
(SPOC PDCSAP S71+72, QLP SAP S71+72, QLP SAP S98 t>3996.7). Envelope width tied to numax (FWHM = 0.66 numax^0.88),
background = 2 Harvey + white, chi2-2dof likelihood on independent bins, EB harmonics +-0.4 uHz excluded.
usage: seis_prof.py -> seis_prof.json"""
import sys, glob, json, numpy as np
from astropy.io import fits
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from common import hlsp, D
from seis import psd, f_eb, harvey
from seis_check import resid

HERE = __file__.rsplit('/', 1)[0]


def qsap(sec, tmin=-np.inf):
    f = f'{D}/tess/qlp98.fits' if sec == 98 else glob.glob(f'{D}/tess/hlsp_qlp*s{sec:04d}*.fits')[0]
    d = fits.open(f)[1].data; t, y, q = d['TIME'], d['SAP_FLUX'].astype(float), d['QUALITY']
    ok = np.isfinite(t) & np.isfinite(y) & (q == 0) & (t > tmin)
    return t[ok], y[ok] / np.median(y[ok])


out = {}
for lab, parts in [('S71+72 SPOC PDCSAP', [hlsp(71)[:2], hlsp(72)[:2]]), ('S71+72 QLP SAP', [qsap(71), qsap(72)]), ('S98 QLP SAP', [qsap(98, 3996.7)])]:
    tt, rr = zip(*[resid(t, y) for t, y in parts]); t, r = np.concatenate(tt), np.concatenate(rr)
    fr, p, dfn = psd(t, r)
    keep = (fr > 3) & (fr < 280)
    for k in range(1, 40):
        keep &= np.abs(fr - k * f_eb) > 0.4
    idx = np.where(keep)[0][::max(1, int(round(dfn / 0.05)))]
    ff, pp = fr[idx], p[idx]

    def nll(z, nm):
        a1, b1, a2, b2, W, H = np.exp(z)
        m = harvey(ff, a1, b1) + harvey(ff, a2, b2) + W
        if nm:
            m = m + H * np.exp(-(ff - nm)**2 / (2 * (0.66 * nm**0.88 / 2.355)**2))
        return np.sum(np.log(m) + pp / m)

    z0 = np.log([600, 4, 300, 20, np.median(pp[ff > 150]), 3000])
    fit = lambda nm: min((minimize(nll, z0 + np.log([s1, s2, 1, 1, 1, 1]), args=(nm,), method='Nelder-Mead', options=dict(maxiter=8000, maxfev=8000, xatol=1e-4, fatol=1e-4))
                          for s1 in [0.5, 1, 2] for s2 in [0.5, 1, 2.5]), key=lambda r_: r_.fun)
    base = fit(None)
    grid = np.arange(6, 32.1, 0.5)
    prof = np.array([fit(nm).fun for nm in grid])
    i = np.argmin(prof); dl = base.fun - prof[i]
    ci = grid[prof - prof[i] < 0.5]
    out[lab] = dict(numax_best=float(grid[i]), numax_1sigma=[float(ci.min()), float(ci.max())], delta_nll=float(dl),
                    profile=dict(zip(map(float, grid), map(float, base.fun - prof))))
    print(f'{lab:20s}: best numax = {grid[i]:.1f} uHz (Delta nll = 0.5 range {ci.min():.1f}-{ci.max():.1f}); envelope improves -lnL by {dl:.1f} (2 extra params)')
    print('     Delta(-lnL) vs numax: ' + ' '.join(f'{g:.0f}:{v:.1f}' for g, v in zip(grid[::4], (base.fun - prof)[::4])))
json.dump(out, open(f'{HERE}/seis_prof.json', 'w'), indent=1)
