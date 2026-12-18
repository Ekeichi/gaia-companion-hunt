"""Validation gate for Step 3 -- must pass before any grid is run.

Checks
  1. templates load, magnitudes / epochs / noise look sane
  2. the injected reflex lies EXACTLY in the 4-dim orbital subspace
     span{X sin psi, Y sin psi, X cos psi, Y cos psi} (the convention claim)
  3. a strong injected companion is recovered at the right period
  4. the amplitude scales exactly linearly with alpha (so the SNR axis is real)
  5. timing of one detection statistic
"""
import sys, time
import numpy as np
sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H

print("=" * 78)
print("1. REAL DR4 PRERELEASE TEMPLATES (epochalypse repo, ESA prerelease)")
print("=" * 78)
tpl = H.load_templates(verbose=True)
print(f"\n  {len(tpl)} usable templates, "
      f"G from {tpl[0]['gmag']:.2f} to {tpl[-1]['gmag']:.2f}")

print("\n" + "=" * 78)
print("2. CONVENTION CHECK: is the reflex inside the 4-dim orbital subspace?")
print("=" * 78)
T = tpl[3]
rng = np.random.default_rng(7)
al_sig, reflex, truth = H.inject(T, 5.0, 0.3, 2.0, seed=11, rng=rng)
t, psi, pfac, sigma = T['t_yr'], T['psi'], T['pfac'], T['sigma']
w = 1.0 / sigma**2
# build ONLY the 4 orbital columns at the TRUE (P, e, M0) and fit the reflex
X, Y = H.orbit_xy(truth['period_yr'], truth['ecc'],
                  np.radians(truth['M0']), t)
s, c = np.sin(psi), np.cos(psi)
Dor = np.column_stack([X * s, Y * s, X * c, Y * c])
chi2, p = H.wls_chi2(Dor, reflex, w)
rms = np.sqrt(np.mean((reflex - Dor @ p) ** 2))
print(f"  |reflex| rms              = {np.std(reflex):.6f} mas")
print(f"  residual rms after 4-col  = {rms:.3e} mas   (should be ~1e-13)")
print(f"  ratio residual/signal     = {rms/np.std(reflex):.3e}")
print(f"  -> convention claim {'CONFIRMED' if rms < 1e-8*np.std(reflex) else '*** FAILED ***'}")
print(f"  injected alpha = {truth['alpha_mas']:.4f} mas ; "
      f"recovered |(A,B,F,G)| = {np.hypot(p[0],p[1]):.4f} / {np.hypot(p[2],p[3]):.4f}")
print(f"  a1 from the fit = {H.a1_from_coeffs(p):.6f} mas "
      f"(this is alpha; should equal {truth['alpha_mas']:.6f})")
print(f"  injected SNR = {truth['snr']:.2f}")

print("\n" + "=" * 78)
print("3. LINEARITY OF THE AMPLITUDE IN alpha")
print("=" * 78)
for a in (0.5, 1.0, 2.0, 4.0):
    al, ref, tr = H.inject(T, 5.0, 0.3, a, seed=11, rng=np.random.default_rng(7))
    _, pp = H.wls_chi2(Dor, ref, w)
    amp = H.a1_from_coeffs(pp)
    print(f"  alpha_in={a:5.2f}  ->  a1_fit={amp:8.5f}   ratio={amp/a:.6f}")

print("\n" + "=" * 78)
print("4. RECOVERY OF A STRONG COMPANION  (real epochs, real sigma, real noise)")
print("=" * 78)
for i, T in enumerate([tpl[0], tpl[5], tpl[-1]]):
    sig_med = np.median(T['sigma'])
    N = T['n_epochs']
    for P, snr, ecc in ((2.0, 20.0, 0.1), (5.0, 20.0, 0.5), (2.0, 10.0, 0.1)):
        alpha = H.alpha_for_snr(P, snr, sig_med, N)
        sig, ref, tr = H.inject(T, P, ecc, alpha, seed=100 + i,
                                rng=np.random.default_rng(1000 + i))
        y, s_eff = H.add_noise(sig, T, seed=500 + i)
        d, cell, c0 = H.detect_statistic(T['t_yr'], T['psi'], T['pfac'], y, s_eff)
        ok = "OK " if abs(cell['period'] - P) / P < 0.15 else "MISS"
        print(f"  G={T['gmag']:5.2f} N={N:3d} | inject P={P:4.1f} e={ecc:.1f} "
              f"SNR={snr:4.1f} (alpha={alpha*1000:6.3f} uas) -> {ok} "
              f"P_rec={cell['period']:6.2f} e_rec={cell['ecc']:.2f} "
              f"dchi2={d:9.2f} a1_rec={cell['alpha_amp']:.4f}")

print("\n" + "=" * 78)
print("5. TIMING")
print("=" * 78)
T = tpl[3]
y, s_eff = H.add_noise(H.inject(T, 3.0, 0.3, 1.0, seed=3,
                                rng=np.random.default_rng(3))[0], T, seed=9)
t0 = time.time()
d, cell, c0 = H.detect_statistic(T['t_yr'], T['psi'], T['pfac'], y, s_eff)
dt = time.time() - t0
ng = len(H.DEFAULT_PERIODS) * len(H.DEFAULT_ECCS) * len(H.DEFAULT_M0)
print(f"  grid = {len(H.DEFAULT_PERIODS)}P x {len(H.DEFAULT_ECCS)}e x "
      f"{len(H.DEFAULT_M0)}M0 = {ng} cells in {dt:.2f} s")
print(f"  -> a 1500-injection campaign ~= {1500*dt/60:.1f} min")
