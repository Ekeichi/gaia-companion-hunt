#!/usr/bin/env python3
"""Claude #3: period profiles on HD 114762 and Gaia-4 first.

Both have P well INSIDE the 5.5 yr baseline, so astrometry alone must give a
single sharp minimum near the published period.  If it does not, it is a bug.

Also reports chi2/dof (Claude #4: one consistent error source -- the prerelease
errors, which give chi2/dof ~ 1 on the clean stars).
"""
import sys
import numpy as np
sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H
import reallib as L
import search2 as S

TARGETS = [(3937211745905473024, 'HD 114762', 83.9),
           (1457486023639239296, 'Gaia-4', 571.3),
           (4318465066420528000, 'Gaia BH3', 4235.86)]

out = []
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.append(s)

P("=" * 96)
P("CLAUDE #3 -- PERIOD PROFILES.  Astrometry alone, prerelease errors.")
P("=" * 96)
P("")

res_all = {}
for sid, name, Ppub in TARGETS:
    d = L.load_source(sid)
    t, psi, pfac, y, sig = d['t'], d['psi'], d['pfac'], d['al'], d['sig']
    w = 1.0 / sig**2
    c5, _ = H.wls_chi2(H.astro_columns(t, psi, pfac), y, w)
    dof5 = len(t) - 5
    P(f"  {name}  (source {sid})  G={d['gmag']:.2f}  N={len(t)}  "
      f"transits={len(set(d['transit'].tolist()))}")
    P(f"    5-param chi2/dof = {c5/dof5:.3f}   "
      f"(~1 means the prerelease errors are the right source)")
    P(f"    published P = {Ppub:.2f} d")

    # coarse profile over the whole range
    Pn, dnu = S.period_grid()
    chi2_null, rows = S.period_profile(t, psi, pfac, y, sig, P_grid=Pn)
    dch = np.array([r['dchi2'] for r in rows])
    Pr = np.array([r['P'] for r in rows])
    k = int(np.argmax(dch))
    P(f"    global best  P = {Pr[k]*365.25:10.2f} d   "
      f"dchi2 = {dch[k]:10.1f}   e = {rows[k]['e']:.3f}   "
      f"a0 = {rows[k]['a0']:.4f} mas")
    P(f"    ratio to published = {Pr[k]*365.25/Ppub:.4f}")

    # fine profile around the published period (+-30%)
    Pf = np.exp(np.linspace(np.log(Ppub*0.7/365.25), np.log(Ppub*1.3/365.25), 60))
    _, rowsf = S.period_profile(t, psi, pfac, y, sig, P_grid=Pf)
    dchf = np.array([r['dchi2'] for r in rowsf])
    Pfv = np.array([r['P'] for r in rowsf])
    kf = int(np.argmax(dchf))
    # dchi2 = 1 width
    above = Pfv[dchf >= dchf[kf] - 1.0]
    if len(above) > 1:
        lo, hi = above.min()*365.25, above.max()*365.25
        P(f"    local (fine) best  P = {Pfv[kf]*365.25:10.2f} d   "
          f"dchi2 = {dchf[kf]:10.1f}")
        P(f"      dchi2=1 width: {lo:.1f} .. {hi:.1f} d  "
          f"(+/- {0.5*(hi-lo):.1f} d, {50*(hi-lo)/((hi+lo)/2):.1f} %)")
    else:
        lo = hi = float('nan')
        P(f"    local (fine) best  P = {Pfv[kf]*365.25:10.2f} d   "
          f"dchi2 = {dchf[kf]:10.1f}   (width not bracketed)")

    # is the published period inside the dchi2=1 interval?
    inside = (lo <= Ppub <= hi) if np.isfinite(lo) else None
    P(f"      published P inside that interval? "
      f"{'YES' if inside else ('NO' if inside is False else '?')}")
    res_all[name] = dict(P=Pr, dch=dch, Pf=Pfv, dchf=dchf,
                         best=Pr[k]*365.25, bestf=Pfv[kf]*365.25,
                         lo=lo, hi=hi, Ppub=Ppub, c5dof=c5/dof5)
    P("")

# ------------------------------------------------------------------ plot
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(TARGETS), 2, figsize=(13, 3.4*len(TARGETS)))
    for i, (sid, name, Ppub) in enumerate(TARGETS):
        r = res_all[name]
        ax = axes[i, 0]
        ax.plot(r['P']*365.25, r['dch'], 'k-', lw=0.9)
        ax.axvline(Ppub, color='r', ls='--', lw=1.0, label='published')
        ax.set_xscale('log'); ax.set_xlabel('P (d)'); ax.set_ylabel(r'$\Delta\chi^2$')
        ax.set_title(f'{name} -- global profile', fontsize=10)
        ax.legend(fontsize=8)
        ax = axes[i, 1]
        ax.plot(r['Pf']*365.25, r['dchf'], 'k.-', lw=0.9, ms=3)
        ax.axvline(Ppub, color='r', ls='--', lw=1.0, label='published')
        ax.axhline(r['dchf'].max()-1.0, color='b', ls=':', lw=1.0, label=r'$\Delta\chi^2=$max$-1$')
        ax.set_xscale('log'); ax.set_xlabel('P (d)')
        ax.set_title(f'{name} -- fine profile (+/-30%)', fontsize=10)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('/Users/antoine/gaia_hunt/mine/fig_period_profiles.png', dpi=110)
    P("written: fig_period_profiles.png")
except Exception as e:
    P(f"(plot failed: {e})")

open('/Users/antoine/gaia_hunt/mine/profile3_report.txt', 'w').write("\n".join(out))
print("\nwritten: profile3_report.txt")
