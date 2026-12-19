#!/usr/bin/env python3
"""Ajustement indépendant de l'orbite de Gaia DR4 2543287600409224192 sur les résidus DR4 (dr4lib).

  cd step3_dr4 && JAX_PLATFORMS=cpu python ../step4_nss/dossiers/2543287600409224192/fit.py
  -> fit_results.json, fit_samples.npz, profile.npz (dans ce dossier)

1. meilleur ajustement (Nelder-Mead sur ln P, e, M0 ; Thiele-Innes linéaires), éléments de Campbell,
   correction de parallaxe (le 6p a absorbé une partie de l'orbite : Δβ = -K E c)
2. profils χ²(P) et χ²(e) sur grille (M0 optimisé)
3. MCMC (Metropolis adaptatif, ln P / e / M0, Thiele-Innes marginalisés) avec χ² / s, s = 2,65 et s_tr
4. bootstrap sauvage par transit (signes ±1 par transit sur les résidus, puis réajustement)
5. jackknife par transit (levier de chaque transit)
6. modèles concurrents : accélération (t²), + jerk (t³), orbite à P > durée, angle de balayage, combinaisons
7. second signal dans les résidus après l'orbite
8. DR3 : accélération et parallaxes prédites par l'orbite sur la fenêtre DR3, comparées aux valeurs publiées
9. bruit en excès et RUWE prédits par l'orbite seule
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'step3_dr4'))
import dr4lib as D  # noqa: E402

SID = 2543287600409224192
OUT = os.path.dirname(os.path.abspath(__file__))
DAY = 365.25
HUNT = dict(P_d=1067.8472701562646, e=0.8306790178122317, M0=0.6345367543459468)
rng = np.random.default_rng(20261219)

d = D.residuals(SID)
fit = D.Fit(d)
t, psi, r, sig, X, K = (d[k] for k in ('t', 'psi', 'r', 'sig', 'X', 'K'))
w = 1 / sig ** 2
N = len(r)
o = np.argsort(t)
lab = np.empty(N, int)
lab[o] = np.cumsum(np.r_[0, np.diff(t[o]) * DAY * 86400 > 60])   # même définition du transit que hunt.py
NTR = lab.max() + 1
span_d = float(np.ptp(t)) * DAY


def cols(P_d, e, M0):
    return D.project(D.orbit_cols(P_d / DAY, e, M0, t, psi), X, K)


def chi2(th, y=r, ww=w):
    """θ = (ln P_d, e, M0) -> (χ², coeffs, E)."""
    lnP, e, M0 = th
    if not (0 <= e < 0.98):
        return np.inf, None, None
    E = cols(np.exp(lnP), e, M0 % (2 * np.pi))
    c, p = D._wls(E, y, ww)
    return c, p, E


def refine(th0, y=r, ww=w):
    f = lambda th: chi2(th, y, ww)[0]
    best = None
    for dth in ([0, 0, 0], [0.02, 0, 0], [-0.02, 0, 0], [0, -0.05, 0.1]):
        s = minimize(f, np.add(th0, dth), method='Nelder-Mead',
                     options=dict(xatol=1e-7, fatol=1e-6, maxiter=4000, initial_simplex=None))
        if best is None or s.fun < best.fun:
            best = s
    return best.x, best.fun


def s_transit(res):
    W = np.bincount(lab, w)
    rb = np.bincount(lab, res * w) / W
    return float(np.sum(W * rb ** 2) / max(NTR - 13, 1))


def campbell(p):
    """dr4lib p = [p0, p1, p2, p3] : Δα* = p0 X + p1 Y, Δδ = p2 X + p3 Y -> Gaia B, G, A, F."""
    B, G, A, F = p
    k = (A * A + B * B + F * F + G * G) / 2
    j = A * G - B * F
    a = np.sqrt(k + np.sqrt(max(k * k - j * j, 0)))
    inc = np.degrees(np.arccos(np.clip(j / a ** 2, -1, 1)))
    wpO = np.arctan2(B - F, A + G)
    wmO = np.arctan2(-B - F, A - G)
    om, Om = (wpO + wmO) / 2, (wpO - wmO) / 2
    if Om < 0:                     # Ω dans [0, π) : ambiguïté (ω, Ω) <-> (ω+π, Ω+π) sans vitesses radiales
        Om, om = Om + np.pi, om + np.pi
    return dict(a0=float(a), inc=float(inc), omega=float(np.degrees(om) % 360), Omega=float(np.degrees(Om) % 360))


def summary(x):
    q = np.percentile(x, [2.5, 16, 50, 84, 97.5])
    return dict(med=float(q[2]), lo68=float(q[1]), hi68=float(q[3]), lo95=float(q[0]), hi95=float(q[4]))


res = {}
chi2_0 = float(np.sum(w * r * r))

# ── 1. meilleur ajustement ──────────────────────────────────────────────────
th0 = np.array([np.log(HUNT['P_d']), HUNT['e'], HUNT['M0']])
thb, cb = refine(th0)
_, pb, Eb = chi2(thb)
mb = Eb @ pb
dbeta = -(K @ (D.orbit_cols(np.exp(thb[0]) / DAY, thb[1], thb[2], t, psi) @ pb))
cov_lin = np.linalg.inv((Eb * w[:, None]).T @ Eb)
s_ccd = cb / (N - 13)
s_tr = s_transit(r - mb)
t0_yr = t[0]                                    # M = n (t - t[0]) + M0 (convention de dr4lib)
P_yr = np.exp(thb[0]) / DAY
Tp_yr = t0_yr - (thb[2] % (2 * np.pi)) / (2 * np.pi) * P_yr
res['best'] = dict(P_d=float(np.exp(thb[0])), e=float(thb[1]), M0=float(thb[2] % (2 * np.pi)),
                   coeffs_dr4lib=pb.tolist(), chi2=float(cb), chi2_null=chi2_0, dchi2=float(chi2_0 - cb),
                   chi2_dof=float(s_ccd), s_tr=float(s_tr), F=float((chi2_0 - cb) / s_tr), n=N, n_transits=int(NTR),
                   span_d=span_d, Tp_yr_rel_2017p5=float(Tp_yr),
                   parallax_shift_mas=float(dbeta[2]), pm_shift_masyr=[float(dbeta[3]), float(dbeta[4])],
                   **campbell(pb))
print('best', json.dumps(res['best'], indent=1))

# ── 2. profils ──────────────────────────────────────────────────────────────
nu = np.arange(DAY / 20000, DAY / 150, 1 / (span_d / DAY) / 20)      # cycles/an, 20 points par pic
Pg = DAY / nu
eg = np.round(np.arange(0, 0.97, 0.03), 3)
PP, EE = (a.ravel() for a in np.meshgrid(Pg / DAY, eg, indexing='ij'))
cs, M0s = fit.scan(PP, EE)
cs = cs.reshape(len(Pg), len(eg))
np.savez(os.path.join(OUT, 'profile.npz'), P_d=Pg, e=eg, chi2=cs)
prof_P = cs.min(axis=1)
near = np.abs(nu - DAY / res['best']['P_d']) < 0.25
res['profile'] = dict(
    chi2_min_grid=float(cs.min()),
    best_long_P_gt_span=dict(P_d=float(Pg[Pg > span_d][np.argmin(prof_P[Pg > span_d])]),
                             dchi2_vs_best=float(prof_P[Pg > span_d].min() - cb)),
    best_P_lt_span_far=dict(P_d=float(Pg[~near][np.argmin(prof_P[~near])]), dchi2_vs_best=float(prof_P[~near].min() - cb)),
    chi2_vs_e_at_bestP=[[float(e), float(c - cb)] for e, c in zip(eg, cs[near].min(axis=0))])

# intervalles de profil : P et e (M0, Thiele-Innes réoptimisés)
def prof_interval(idx, grid, s):
    out = []
    for g in grid:
        if idx == 0:
            f = lambda q: chi2([np.log(g), q[0], q[1]])[0]
            s0 = minimize(f, thb[1:], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-5))
        else:
            f = lambda q: chi2([q[0], g, q[1]])[0]
            s0 = minimize(f, [thb[0], thb[2]], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-5))
        out.append(s0.fun - cb)
    out = np.array(out)
    ok = grid[out / s < 1]
    ok95 = grid[out / s < 4]
    return [float(ok.min()), float(ok.max())], [float(ok95.min()), float(ok95.max())]

Pp = np.exp(thb[0]) * np.linspace(0.85, 1.2, 71)
ep = np.linspace(max(thb[1] - 0.25, 0), min(thb[1] + 0.13, 0.975), 77)
res['profile_intervals'] = {}
for name, s in (('s_ccd', s_ccd), ('s_tr', s_tr)):
    res['profile_intervals'][name] = dict(P_d_68_95=prof_interval(0, Pp, s), e_68_95=prof_interval(1, ep, s))
print('profile', json.dumps(res['profile_intervals'], indent=1))

# ── 3. MCMC ─────────────────────────────────────────────────────────────────
def logpost(th, s):
    c, p, E = chi2(th)
    if not np.isfinite(c):
        return -np.inf, None, None
    M = (E * w[:, None]).T @ E
    return -0.5 * c / s - 0.5 * np.linalg.slogdet(M / s)[1], p, M


def mcmc(s, n=24000, burn=4000):
    th = thb.copy()
    lp, p, M = logpost(th, s)
    C = np.diag([3e-3, 1e-2, 3e-2]) ** 2
    chain, hist, acc = [], [], 0
    for i in range(n):
        prop = rng.multivariate_normal(th, C * 2.38 ** 2 / 3)
        lq, pq, Mq = logpost(prop, s)
        if np.log(rng.uniform()) < lq - lp:
            th, lp, p, M = prop, lq, pq, Mq
            if i >= burn:
                acc += 1
        hist.append(th)
        if i >= burn:
            c = rng.multivariate_normal(p, s * np.linalg.inv(M))     # Thiele-Innes conditionnels
            chain.append([*th, *c])
        if i in (1000, 2000, 3000):                                   # adaptation pendant le rodage seulement
            C = np.cov(np.array(hist[i // 2:]).T) + np.diag([1e-6, 1e-5, 1e-5]) ** 2
    return np.array(chain), acc / (n - burn)


for name, s in (('s_ccd', s_ccd), ('s_tr', s_tr)):
    # première passe courte pour la covariance de proposition
    ch, acc = mcmc(s)
    camp = np.array([[campbell(c[3:])[k] for k in ('a0', 'inc', 'omega', 'Omega')] for c in ch[::4]])
    par = np.array([-(K @ (D.orbit_cols(np.exp(c[0]) / DAY, c[1], c[2], t, psi) @ c[3:]))[2] for c in ch[::20]])
    np.savez(os.path.join(OUT, f'mcmc_{name}.npz'), lnP=ch[:, 0], e=ch[:, 1], M0=ch[:, 2], coeffs=ch[:, 3:],
             a0=camp[:, 0], inc=camp[:, 1], omega=camp[:, 2], Omega=camp[:, 3], dplx=par)
    res[f'mcmc_{name}'] = dict(s=float(s), acceptance=float(acc), n=len(ch), P_d=summary(np.exp(ch[:, 0])),
                               e=summary(ch[:, 1]), a0_mas=summary(camp[:, 0]), inc_deg=summary(camp[:, 1]),
                               parallax_shift_mas=summary(par))
    print(name, json.dumps(res[f'mcmc_{name}'], indent=1))

# ── 4. bootstrap sauvage par transit ─────────────────────────────────────────
eps = (r - mb) * np.sqrt(NTR / (NTR - 13))       # résidus regonflés des 13 paramètres ajustés
boot = []
for b in range(300):
    v = rng.choice([-1.0, 1.0], NTR)[lab]
    ys = mb + eps * v
    thx, cx = refine(thb, ys)
    _, px, _ = chi2(thx, ys)
    boot.append([np.exp(thx[0]), thx[1], campbell(px)['a0'], campbell(px)['inc'], float(np.sum(w * ys * ys) - cx)])
boot = np.array(boot)
np.save(os.path.join(OUT, 'boot.npy'), boot)
res['wild_bootstrap_transit'] = dict(n=len(boot), P_d=summary(boot[:, 0]), e=summary(boot[:, 1]),
                                     a0_mas=summary(boot[:, 2]), inc_deg=summary(boot[:, 3]))
print('boot', json.dumps(res['wild_bootstrap_transit'], indent=1))

# ── 5. jackknife par transit ────────────────────────────────────────────────
jk = []
for k in range(NTR):
    m = lab != k
    ww = np.where(m, w, 0.0)
    thx, cx = refine(thb, r, ww)
    _, px, _ = chi2(thx, r, ww)
    tk = float(np.mean(t[~m]))
    phase = ((tk - Tp_yr) / P_yr) % 1
    jk.append([k, tk, phase, np.exp(thx[0]), thx[1], campbell(px)['a0'],
               float(np.sum(w[~m] * r[~m] ** 2) - np.sum(w[~m] * (r[~m] - mb[~m]) ** 2))])
jk = np.array(jk)
np.save(os.path.join(OUT, 'jackknife.npy'), jk)
top = jk[np.argsort(-jk[:, 6])[:6]]
res['jackknife_transit'] = dict(
    P_d_range=[float(jk[:, 3].min()), float(jk[:, 3].max())], e_range=[float(jk[:, 4].min()), float(jk[:, 4].max())],
    a0_range=[float(jk[:, 5].min()), float(jk[:, 5].max())],
    top_transits_by_dchi2=[dict(t_yr=round(x[1], 3), phase=round(x[2], 3), dchi2_contrib=round(x[6], 1),
                                P_without=round(x[3], 1), e_without=round(x[4], 3), a0_without=round(x[5], 3)) for x in top],
    n_transits_within_0p05_phase_of_periastron=int(np.sum((jk[:, 2] < 0.05) | (jk[:, 2] > 0.95))))
print('jk', json.dumps(res['jackknife_transit'], indent=1))

# ── 6. modèles concurrents ──────────────────────────────────────────────────
def lin(Ecols):
    return D._wls(D.project(Ecols, X, K), r, w)[0]

sp, cp = np.sin(psi), np.cos(psi)
acc2 = np.column_stack([t ** 2 * sp, t ** 2 * cp])
acc4 = np.column_stack([acc2, t ** 3 * sp, t ** 3 * cp])
psiM = np.column_stack([f(k * psi) for k in (2, 3, 4) for f in (np.cos, np.sin)])
orbE = D.orbit_cols(np.exp(thb[0]) / DAY, thb[1], thb[2], t, psi)
models = {'acceleration (2)': (acc2, 2), 'acceleration + jerk (4)': (acc4, 4),
          'angle de balayage k=2..4 (6)': (psiM, 6), 'acc+jerk + angle (10)': (np.column_stack([acc4, psiM]), 10),
          'orbite (7)': (orbE, 7), 'orbite + angle (13)': (np.column_stack([orbE, psiM]), 13)}
res['models'] = {}
for name, (E_, k) in models.items():
    c = lin(E_)
    ex = (r - D.project(E_, X, K) @ D._wls(D.project(E_, X, K), r, w)[1])
    res['models'][name] = dict(chi2=float(c), dchi2=float(chi2_0 - c), k=k, chi2_dof=float(c / (N - 6 - k)),
                               s_tr=float(s_transit(ex)), dBIC_tr=float((chi2_0 - c) / s_tr - k * np.log(NTR)))
# orbite + angle avec P, e, M0 libres
thx, cx = refine(thb, r - D.project(psiM, X, K) @ D._wls(D.project(psiM, X, K), r, w)[1])
res['models']['orbite libre après angle'] = dict(P_d=float(np.exp(thx[0])), e=float(thx[1]))
print('models', json.dumps(res['models'], indent=1))

# ── 7. second signal ────────────────────────────────────────────────────────
f2 = D.Fit(dict(d, r=r - mb))
r2 = f2.search()
res['second_signal'] = dict(P_d=float(r2['P'] * DAY), e=float(r2['e']), a0=float(r2['a0']), dchi2=float(r2['dchi2']),
                            F_equiv=float(r2['dchi2'] / s_tr))
print('second', res['second_signal'])

# ── 8. fenêtre DR3 ──────────────────────────────────────────────────────────
# DR3 : 2014-07-25 -> 2017-05-28, époque de référence 2016.0 ; t de dr4lib = années depuis 2017.5
Xs, Ys = D.kepler_xy(P_yr, thb[1], thb[2], t)
B_, G_, A_, F_ = pb
al_orb = (B_ * Xs + G_ * Ys) * sp + (A_ * Xs + F_ * Ys) * cp     # orbite non projetée, le long du balayage
m3 = t <= 2017.405 - 2017.5
tt = t - (2016.0 - 2017.5)
base5 = np.column_stack([sp, cp, X[:, 2], tt * sp, tt * cp])
acc7 = np.column_stack([base5, 0.5 * tt ** 2 * sp, 0.5 * tt ** 2 * cp])
out8 = {}
for name, Bm in (('5p', base5), ('7p_acc', acc7)):
    p = np.linalg.lstsq(Bm[m3] * np.sqrt(w[m3])[:, None], al_orb[m3] * np.sqrt(w[m3]), rcond=None)[0]
    out8[name] = dict(dplx=float(p[2]), dpm=[float(p[3]), float(p[4])])
    if name == '7p_acc':
        out8[name]['accel_ra_dec_half_t2_convention'] = [float(p[5]), float(p[6])]
        res_al = al_orb[m3] - Bm[m3] @ p
        out8[name]['rms_resid_mas'] = float(np.sqrt(np.mean(res_al ** 2)))
    else:
        out8[name]['rms_resid_mas'] = float(np.sqrt(np.mean((al_orb[m3] - Bm[m3] @ p) ** 2)))
plx_true = 12.386167692716313 + dbeta[2]
out8['plx_true_mas'] = float(plx_true)
out8['observed'] = dict(dr3_5p_plx=12.581689, dr3_acc_plx=12.117184, dr3_accel_ra=[-1.0765, 0.1749],
                        dr3_accel_dec=[3.2149, 0.0788], dr3_eps=0.5005, dr4_eps=0.6603, dr4_6p_plx=12.386168)
out8['n_epochs_dr3_window'] = int(m3.sum())
# même exercice sur la fenêtre DR4 complète (6p) : contrôle de cohérence du modèle
p6 = np.linalg.lstsq(X * np.sqrt(w)[:, None], al_orb * np.sqrt(w), rcond=None)[0]
out8['dr4_6p_dplx_check'] = float(p6[2])
res['dr3'] = out8
print('dr3', json.dumps(out8, indent=1))

# ── 9. bruit en excès et RUWE prédits ───────────────────────────────────────
def excess(res_, s_):
    """ε tel que Σ r²/(σ²+ε²) = ddl (définition AGIS, approchée)."""
    dof = len(res_) - 6
    if np.sum(res_ ** 2 / s_ ** 2) <= dof:
        return 0.0
    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.sum(res_ ** 2 / (s_ ** 2 + mid ** 2)) > dof else (lo, mid)
    return (lo + hi) / 2

u0 = np.sqrt(chi2_0 / (N - 6)) / 3.2379699            # normalisation RUWE de cette étoile
sims = []
for _ in range(200):
    noise = rng.normal(0, sig)
    y4 = D.project(al_orb + noise, X, K)
    y3 = (al_orb + noise)[m3]
    p3 = np.linalg.lstsq(base5[m3] * np.sqrt(w[m3])[:, None], y3 * np.sqrt(w[m3]), rcond=None)[0]
    r3 = y3 - base5[m3] @ p3
    sims.append([excess(y4, sig), np.sqrt(np.sum(w * y4 ** 2) / (N - 6)) / u0, excess(r3, sig[m3]),
                 np.sqrt(np.sum(w[m3] * r3 ** 2) / (m3.sum() - 5))])
sims = np.array(sims)
res['excess_ruwe'] = dict(u0=float(u0), pred_dr4_eps=summary(sims[:, 0]), pred_dr4_ruwe=summary(sims[:, 1]),
                          pred_dr3_eps=summary(sims[:, 2]), pred_dr3_unit_weight_error=summary(sims[:, 3]),
                          obs_dr4_eps=0.6603, obs_dr4_ruwe=3.238, obs_dr3_eps=0.5005, obs_dr3_ruwe=2.763,
                          ruwe_after_orbit=float(np.sqrt(cb / (N - 13)) / u0))
print('excess', json.dumps(res['excess_ruwe'], indent=1))

json.dump(res, open(os.path.join(OUT, 'fit_results.json'), 'w'), indent=1, ensure_ascii=False)
print('ok')
