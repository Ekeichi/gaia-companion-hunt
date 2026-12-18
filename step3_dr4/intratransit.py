#!/usr/bin/env python3
"""Review point 3: how much of the error is SHARED within a transit?

Model (random effect, one shared term per transit):
    y_ij = m(t_i) + s_i + e_ij ,   s_i ~ N(0, tau^2) ,  e_ij ~ N(0, sigma^2)
`e` is the CCD-level error, `s` the per-transit shared error.

Because m is very nearly constant inside one transit (seconds vs months):

  * the scatter of the 10 CCD values ABOUT their transit mean estimates sigma^2
    with the shared term cancelling exactly  ->  sigma_hat^2
  * the scatter of the transit MEANS about the fitted model estimates
    tau^2 + sigma^2/10                        ->  v
  * therefore   tau_hat^2 = v - sigma_hat^2/10

The reported per-CCD sigma is compared against sigma_hat: if sigma_hat >> sigma
the error bars are wrong; if tau_hat > 0 the effective number of independent
measurements per transit is far below 10.
"""
import sys
import numpy as np
sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H
import reallib as L

# Known-answer annotations (see known_answers.md): which of the 12 are published
# companions.  Filled in from the literature check; unknown until then.
KNOWN = {}

rows = []
for sid in L.source_ids():
    d = L.load_source(sid, gate=False)
    t, psi, pfac, y, sig = d['t'], d['psi'], d['pfac'], d['al'], d['sig']
    used = d['used'] > 0.5
    tr = d['transit']
    # keep only AGIS-used CCD measurements
    t, psi, pfac, y, sig, tr = (t[used], psi[used], pfac[used], y[used],
                                sig[used], tr[used])
    D = H.astro_columns(t, psi, pfac)
    chi2, p = H.wls_chi2(D, y, 1.0 / sig**2)
    r = y - D @ p

    # within-transit variance (shared term cancels)
    within, nccd, tmean, tmu = [], [], [], []
    for tid in np.unique(tr):
        m = tr == tid
        k = int(m.sum())
        if k < 3:
            continue
        w = 1.0 / sig[m]**2
        mu = float(np.sum(w * y[m]) / np.sum(w))
        # weighted residual variance about the transit mean
        v = float(np.sum(w * (y[m] - mu)**2) / np.sum(w))
        within.append(v * k / (k - 1))
        nccd.append(k)
        tmu.append(mu)
    within = np.array(within)
    nccd = np.array(nccd)
    tmu = np.array(tmu)

    # transit-mean residuals about the model, evaluated at the transit-mean time
    tt, mm = [], []
    for i, tid in enumerate(np.unique(tr)):
        m = tr == tid
        tt.append(t[m].mean())
        mm.append(m)
    # refit using only one point per transit? simpler: average the model columns
    Dr = []
    for m in mm:
        Dr.append(D[m].mean(axis=0))
    Dr = np.array(Dr)
    rr = tmu - Dr @ p
    v_mean = float(np.var(rr, ddof=5))

    sig_med = float(np.median(sig))
    sig2_med = float(np.median(sig**2))
    sigma_hat2 = float(np.mean(within))
    tau2 = v_mean - sigma_hat2 / np.mean(nccd)
    rows.append(dict(sid=sid, gmag=d['gmag'], ntr=len(tmu), nccd=np.mean(nccd),
                     excess=d['excess'], chi2dof=chi2 / (len(y) - 5),
                     sig_med=sig_med, rms=r.std(),
                     sigma_hat=np.sqrt(sigma_hat2),
                     ratio_sigma=np.sqrt(sigma_hat2) / sig_med,
                     v_mean=np.sqrt(v_mean),
                     tau=np.sqrt(tau2) if tau2 > 0 else 0.0,
                     tau_over_sig=(np.sqrt(tau2) / sig_med) if tau2 > 0 else 0.0,
                     neff=(sig_med**2 * np.mean(nccd)) / (tau2 + sigma_hat2) if (tau2 + sigma_hat2) > 0 else np.nan))

out = []
out.append("=" * 108)
out.append("REVIEW POINT 3 -- HOW MUCH OF THE PER-EPOCH ERROR IS SHARED WITHIN A TRANSIT?")
out.append("=" * 108)
out.append("")
out.append("  y_ij = m(t_i) + s_i + e_ij ,  s_i ~ N(0,tau^2) shared per transit,")
out.append("                                 e_ij ~ N(0,sigma^2) per CCD")
out.append("  sigma_hat from the scatter of the CCDs about their transit mean")
out.append("  tau_hat^2 = Var(transit means about the model) - sigma_hat^2/<n_ccd>")
out.append("")
out.append(f"  {'source_id':>22}{'G':>6}{'ntr':>5}{'CCD/tr':>7}{'sig_med':>9}"
           f"{'sig_hat':>9}{'sig_h/sig':>10}{'tau_hat':>9}{'tau/sig':>9}"
           f"{'n_eff':>7}{'excess':>8}{'chi2/dof':>10}")
out.append("  " + "-" * 104)
for r in sorted(rows, key=lambda r: r['gmag']):
    out.append(f"  {r['sid']:>22}{r['gmag']:>6.2f}{r['ntr']:>5}{r['nccd']:>7.1f}"
               f"{r['sig_med']:>9.4f}{r['sigma_hat']:>9.4f}{r['ratio_sigma']:>10.3f}"
               f"{r['tau']:>9.4f}{r['tau_over_sig']:>9.2f}{r['neff']:>7.2f}"
               f"{r['excess']:>8.2f}{r['chi2dof']:>10.2f}")
out.append("")
out.append("  n_eff = sigma_med^2 * n_ccd / (tau^2 + sigma_hat^2) is the effective number of")
out.append("  INDEPENDENT per-transit measurements.  white-noise calibration assumed it is")
out.append("  n_ccd (~10); if it is much smaller, the sensitivity is overstated by")
out.append("  sqrt(n_ccd / n_eff).")
out.append("")

clean = [r for r in rows if r['excess'] == 0]
out.append("  Sources with excess == 0 (no published companion expected), pooled:")
if clean:
    neff = np.array([r['neff'] for r in clean])
    ncd = np.array([r['nccd'] for r in clean])
    out.append(f"    mean n_ccd = {ncd.mean():.1f}   mean n_eff = {neff.mean():.2f}   "
               f"-> sensitivity overstated by sqrt({ncd.mean():.1f}/{neff.mean():.2f})"
               f" = {np.sqrt(ncd.mean()/neff.mean()):.2f}x")
    tau_s = np.array([r['tau_over_sig'] for r in clean])
    out.append(f"    tau/sigma: median {np.median(tau_s):.2f}  range "
               f"{tau_s.min():.2f}..{tau_s.max():.2f}")
out.append("")

txt = "\n".join(out)
print(txt)
open('/Users/antoine/gaia_hunt/mine/intratransit_report.txt', 'w').write(txt)
print("\nwritten: intratransit_report.txt")
