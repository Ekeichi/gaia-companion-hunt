"""(4) The giant's own variability: power density spectrum after subtracting the eclipse model.
Data: S71+S72 SPOC PDCSAP (200 s, contiguous) and S98 QLP (200 s, BTJD > 3996.7, after the eclipse-free stretch).
EB model = TESS template x per-sector depth scale, times corrected for the light-time effect; only a per-orbit
quadratic is removed (no running median, which would eat the ~1-d oscillations). Fit = 2 Harvey + white + Gaussian
envelope (MLE, chi2 2-dof statistics) with and without the envelope; bins near EB harmonics k/P_EB are dropped.
Expected for L~200 Lsun, Teff 4500 K, R~23 Rsun: numax ~ 12.6 (M/1.9 Msun) uHz, Dnu ~ 1.7 uHz.
NOTE: QLP DET_FLUX is high-passed by QLP; its S98 "hump" at 18 uHz is shaped by that filter -> see seis_check.py / seis_prof.py.
usage: seis.py -> seis.json, seis.png"""
import json, sys, numpy as np
from astropy.timeseries import LombScargle
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from common import hlsp
from ephem import model
from ltte_check import tau
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = __file__.rsplit('/', 1)[0]
J = json.load(open(f'{HERE}/ephem.json'))
tpl = [J['template'][k] for k in ['d1', 'd2', 't14a', 't23a', 't14b', 't23b', 'phase2']]
S = J['sectors']; E_ = np.array([r['E'] for r in S], float); T = np.array([r['Tmin'] for r in S]); w = 1 / np.array([r['err'] for r in S])**2
X = np.vstack([np.ones_like(E_), E_, tau(T)]).T
T0, P, A = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * T))
f_eb = 1 / (P * 86400) * 1e6   # uHz


def prep(sec, tmin=-np.inf):
    t, y, lab = hlsp(sec)
    m = t > tmin
    t, y = t[m], y[m]
    tt = t - A * tau(t)
    sh = 1 - model(tt, tpl, P, T0)
    s = np.linalg.lstsq(np.vstack([np.ones_like(t), -sh]).T, y, rcond=None)[0]
    r = y / (s[0] * (1 - s[1] / s[0] * sh)) - 1
    # per-segment (gap > 0.5 d) quadratic removal
    seg = np.concatenate([[0], np.cumsum(np.diff(t) > 0.5)])
    for k in np.unique(seg):
        mm = seg == k
        if mm.sum() > 50:
            r[mm] -= np.polyval(np.polyfit(t[mm] - t[mm].mean(), r[mm], 2), t[mm] - t[mm].mean())
    ok = np.abs(r) < 6 * 1.4826 * np.median(np.abs(r))
    return t[ok], r[ok] * 1e6, lab


def psd(t, r):
    fr = np.arange(0.5, 300, 0.05)                       # uHz, oversampled
    p = LombScargle(t * 86400, r, normalization='psd').power(fr * 1e-6)
    df_nat = 1e6 / (np.ptp(t) * 86400)
    nyq = 1e6 / (2 * np.median(np.diff(t)) * 86400)
    fr_full = np.arange(0.5, nyq, df_nat)
    pf = LombScargle(t * 86400, r, normalization='psd').power(fr_full * 1e-6)
    cal = np.var(r) / np.trapezoid(pf, fr_full)          # Parseval: one-sided PSD [ppm^2/uHz] integrates to the variance
    return fr, p * cal, df_nat


def harvey(f, a, b):
    return 2 * np.sqrt(2) / np.pi * a**2 / b / (1 + (f / b)**4)


def mdl(q, f, env=True):
    a1, b1, a2, b2, W, H, nm, sg = q
    m = harvey(f, a1, b1) + harvey(f, a2, b2) + W
    return m + (H * np.exp(-(f - nm)**2 / (2 * sg**2)) if env else 0)


if __name__ == '__main__':
    res = {}
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    for j, (lab, parts) in enumerate([('S71+S72 SPOC', [(71, -np.inf), (72, -np.inf)]), ('S98 QLP (t>3996.7)', [(98, 3996.7)])]):
        tt = []; rr = []
        for sec, tmin in parts:
            t, r, _ = prep(sec, tmin); tt.append(t); rr.append(r)
        t, r = np.concatenate(tt), np.concatenate(rr)
        fr, p, dfn = psd(t, r)
        keep = (fr > 3) & (fr < 280)
        for k in range(1, 40):
            keep &= np.abs(fr - k * f_eb) > 0.4
        # MLE for chi2-2dof; oversampling by ~dfn/0.05 makes bins correlated -> use every n-th bin for the likelihood
        step = max(1, int(round(dfn / 0.05)))
        idx = np.where(keep)[0][::step]
        ff, pp = fr[idx], p[idx]
        nll = lambda q, env: np.sum(np.log(mdl(q, ff, env)) + pp / mdl(q, ff, env)) if np.all(np.array(q) > 0) else 1e30
        q0 = [300, 5, 150, 30, np.median(pp[ff > 200]), 3000, 12, 3]
        best = {}
        for env in [True, False]:
            rbest = None
            for nm0 in [6, 9, 12, 15, 20, 25]:
                q = list(q0); q[6] = nm0
                rr_ = minimize(nll, q, args=(env,), method='Nelder-Mead', options=dict(maxiter=20000, maxfev=20000, xatol=1e-4, fatol=1e-4))
                if rbest is None or rr_.fun < rbest.fun:
                    rbest = rr_
            best[env] = rbest
        dl = best[False].fun - best[True].fun
        q = best[True].x
        # numax uncertainty from the profile likelihood (Delta nll = 0.5)
        grid = np.linspace(4, 40, 145); prof = []
        for nm in grid:
            qq = q.copy()
            r_ = minimize(lambda z: nll(np.r_[z[:6], nm, z[6]], True), np.r_[qq[:6], qq[7]], method='Nelder-Mead', options=dict(maxiter=6000, xatol=1e-3, fatol=1e-3))
            prof.append(r_.fun)
        prof = np.array(prof); ok = prof - prof.min() < 0.5
        res[lab] = dict(n=int(len(t)), span_d=float(np.ptp(t)), rms_ppm=float(np.std(r)), white_ppm2_uHz=float(q[4]),
                        numax=float(q[6]), numax_1sigma=[float(grid[ok].min()), float(grid[ok].max())], env_height=float(q[5]), env_sigma=float(q[7]),
                        delta_nll_envelope=float(dl), harvey=[float(x) for x in q[:4]])
        o = res[lab]
        print(f"{lab}: n={o['n']} span={o['span_d']:.1f} d rms={o['rms_ppm']:.0f} ppm; white={o['white_ppm2_uHz']:.1f} ppm2/uHz; "
              f"envelope: numax={o['numax']:.2f} uHz (1-sigma {o['numax_1sigma'][0]:.1f}-{o['numax_1sigma'][1]:.1f}), H={o['env_height']:.0f} ppm2/uHz, "
              f"sigma={o['env_sigma']:.2f} uHz; Delta(-lnL) env vs none = {dl:.1f}")
        a = ax[j]
        a.loglog(fr, p, color='0.75', lw=0.5)
        sm = np.convolve(p, np.ones(40) / 40, mode='same')
        a.loglog(fr, sm, 'k-', lw=1)
        a.loglog(fr, mdl(q, fr, True), 'r-'); a.loglog(fr, mdl(q, fr, False), 'b--')
        for k in range(1, 8):
            a.axvline(k * f_eb, color='g', lw=0.4, ls=':')
        a.set_xlim(2, 300); a.set_ylim(1, 1e5); a.set_xlabel('frequency [uHz]'); a.set_ylabel('PSD [ppm^2/uHz]'); a.set_title(lab)
    plt.tight_layout(); plt.savefig(f'{HERE}/seis.png', dpi=75)
    json.dump(res, open(f'{HERE}/seis.json', 'w'), indent=1)
