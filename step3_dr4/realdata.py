#!/usr/bin/env python3
"""Review point 3: run the FROZEN threshold on real DR4 stars with no known
companion -- using their actual along-scan measurements, not our noise.

The 12 sources in the ESA DR4 prerelease VOTable are real Gaia DR4 epoch
astrometry.  NONE of them is claimed to have a companion, so they are exactly
the adversarial test the review asks for: real noise, real outliers, real
scan-angle systematics -- none of which the white-Gaussian null contains.

Variants, all on the same frozen statistic and grid:
  A  AGIS gate           : used_by_agis_al > 0.5   (what load_templates does)
  B  no gate at all      : every CCD measurement
  C  AGIS gate + 5-sigma clip of the 5-parameter residuals

For each we report chi2/dof of the 5-parameter fit (excess-noise check), the
detection statistic, the best period, and how it compares with the frozen
threshold.  Nothing here is promoted to a candidate.
"""
import json, sys
import numpy as np

sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H
import campaign as C

THR = 25.0
OUT = '/Users/antoine/gaia_hunt/mine/realdata_report.txt'
lin = []


def emit(s=''):
    print(s)
    lin.append(s)


def load_real():
    """Per source: t, psi, pfac, al (REAL), sigma, used, plus per-transit flags."""
    from astropy.table import Table
    t = Table.read(str(H.PRERELEASE), format='votable')
    counts = np.array([len(np.atleast_1d(t['obs_time_tcb'][i]))
                       for i in range(len(t))])
    grp = np.repeat(np.arange(len(t)), counts)
    sid_row = np.asarray(t['source_id'])

    def fl(col, cast=float):
        parts = []
        for x in col:
            a = np.atleast_1d(x if not np.ma.isMaskedArray(x) else x.astype(float))
            parts.append(np.ma.filled(np.asarray(a, dtype=cast), np.nan))
        return np.concatenate(parts)

    ns = np.concatenate([np.atleast_1d(np.ma.filled(
        np.asarray(t['obs_time_tcb'][i], dtype=float), np.nan)) for i in range(len(t))])
    jd = H.GAIA_EPOCH_ORIGIN_JD + ns / (86400.0 * 1e9)
    t_yr = (jd - H.GAIA_EPOCH_JD) / H.DAYS_PER_YEAR
    psi = np.radians(fl(t['scan_pos_angle']))
    pfac = np.repeat(np.asarray(t['parallax_factor_al'], dtype=float), counts)
    al = fl(t['centroid_pos_al'])
    sig = fl(t['centroid_pos_error_al'])
    used = fl(t['used_by_agis_al'])
    excess = np.repeat(np.asarray(t['agis_source_excess_noise'], dtype=float), counts) \
        if 'agis_source_excess_noise' in t.colnames else np.zeros_like(al)
    gmag = np.repeat(np.asarray(t['g_mag'], dtype=float), counts)
    sid = sid_row[grp]

    out = []
    for s in np.unique(sid):
        m = (sid == s) & np.isfinite(t_yr) & np.isfinite(psi) & np.isfinite(pfac) \
            & np.isfinite(al) & np.isfinite(sig) & (sig > 0)
        if m.sum() < 20:
            continue
        o = np.argsort(t_yr[m])
        out.append(dict(source_id=int(s), t=t_yr[m][o], psi=psi[m][o],
                        pfac=pfac[m][o], al=al[m][o], sig=sig[m][o],
                        used=used[m][o], excess=float(np.nanmedian(excess[m])),
                        gmag=float(np.nanmedian(gmag[m])), n=int(m.sum())))
    out.sort(key=lambda d: d['gmag'])
    return out


def fit5(t, psi, pfac, y, sig):
    D = H.astro_columns(t, psi, pfac)
    w = 1.0 / sig**2
    chi2, p = H.wls_chi2(D, y, w)
    return chi2, p, D


src = load_real()
emit("=" * 96)
emit("REVIEW POINT 3 -- FROZEN THRESHOLD ON REAL DR4 STARS WITH NO KNOWN COMPANION")
emit("=" * 96)
emit("")
emit("  Data: ESA Gaia DR4 prerelease epoch astrometry, the 12 real sources shipped")
emit("  in the epochalypse repo.  Their ACTUAL centroid_pos_al values are used here --")
emit("  no simulated noise anywhere in this section.")
emit("")
emit("  WARNING on the sample: these 12 sources were pre-released by ESA as reference")
emit("  epoch astrometry, not drawn as an unbiased sky sample.  They are the best")
emit("  real data available to us, but they are NOT representative of a")
emit("  'poor single-star fit' selection, and 12 is 12.")
emit("")
emit(f"  Frozen threshold: max dchi2 > {THR:.0f}   (threshold.json, unchanged)")
emit("")

# ---------------------------------------------------------------- per source
emit("-" * 96)
emit("A. VARIANT A -- AGIS gate (used_by_agis_al), which is what the null used")
emit("-" * 96)
emit("")
emit(f"  {'source_id':>22}{'G':>6}{'N':>6}{'chi2/dof':>10}{'rms/sig':>9}"
     f"{'excess':>8}{'maxdchi2':>10}{'P_best':>9}{'PASS?':>7}")
emit("  " + "-" * 92)
resA = []
for d in src:
    m = d['used'] > 0.5
    t, psi, pfac = d['t'][m], d['psi'][m], d['pfac'][m]
    y, sig = d['al'][m], d['sig'][m]
    chi2, p, D = fit5(t, psi, pfac, y, sig)
    dof = len(y) - 5
    r = y - D @ p
    dch, cell, c0 = H.detect_statistic(t, psi, pfac, y, sig, **C.GRID)
    resA.append((d, dch, cell, chi2 / dof, np.std(r) / np.median(sig)))
    emit(f"  {d['source_id']:>22}{d['gmag']:>6.2f}{len(y):>6}{chi2/dof:>10.3f}"
         f"{np.std(r)/np.median(sig):>9.3f}{d['excess']:>8.2f}{dch:>10.2f}"
         f"{cell['period']:>9.2f}{'YES' if dch > THR else 'no':>7}")
npA = sum(1 for x in resA if x[1] > THR)
emit("")
emit(f"  -> {npA} of {len(resA)} real companion-free stars pass the frozen threshold")
emit("")

# ---------------------------------------------------------------- variants
emit("-" * 96)
emit("B. VARIANT B -- NO GATE (every CCD measurement, outliers included)")
emit("-" * 96)
emit("")
emit(f"  {'source_id':>22}{'G':>6}{'N':>6}{'chi2/dof':>10}{'rms/sig':>9}"
     f"{'maxdchi2':>10}{'P_best':>9}{'PASS?':>7}")
emit("  " + "-" * 92)
resB = []
for d in src:
    t, psi, pfac, y, sig = d['t'], d['psi'], d['pfac'], d['al'], d['sig']
    chi2, p, D = fit5(t, psi, pfac, y, sig)
    r = y - D @ p
    dch, cell, c0 = H.detect_statistic(t, psi, pfac, y, sig, **C.GRID)
    resB.append((d, dch, cell, chi2 / (len(y) - 5)))
    emit(f"  {d['source_id']:>22}{d['gmag']:>6.2f}{len(y):>6}"
         f"{chi2/(len(y)-5):>10.2f}{np.std(r)/np.median(sig):>9.3f}{dch:>10.2f}"
         f"{cell['period']:>9.2f}{'YES' if dch > THR else 'no':>7}")
npB = sum(1 for x in resB if x[1] > THR)
emit("")
emit(f"  -> {npB} of {len(resB)} pass with the outliers left in")
emit("")

emit("-" * 96)
emit("C. VARIANT C -- AGIS gate + 5-sigma clip of the 5-parameter residuals")
emit("-" * 96)
emit("")
emit(f"  {'source_id':>22}{'G':>6}{'N':>6}{'Nclip':>7}{'chi2/dof':>10}"
     f"{'maxdchi2':>10}{'P_best':>9}{'PASS?':>7}")
emit("  " + "-" * 92)
resC = []
for d in src:
    m = d['used'] > 0.5
    t, psi, pfac, y, sig = d['t'][m], d['psi'][m], d['pfac'][m], d['al'][m], d['sig'][m]
    keep = np.ones(len(y), dtype=bool)
    for _ in range(3):
        chi2, p, D = fit5(t[keep], psi[keep], pfac[keep], y[keep], sig[keep])
        r = y - D @ p
        keep = np.abs(r / sig) < 5.0
    nclip = int((~keep).sum())
    chi2, p, D = fit5(t[keep], psi[keep], pfac[keep], y[keep], sig[keep])
    dch, cell, c0 = H.detect_statistic(t[keep], psi[keep], pfac[keep],
                                       y[keep], sig[keep], **C.GRID)
    resC.append((d, dch, cell))
    emit(f"  {d['source_id']:>22}{d['gmag']:>6.2f}{len(y):>6}{nclip:>7}"
         f"{chi2/(keep.sum()-5):>10.3f}{dch:>10.2f}{cell['period']:>9.2f}"
         f"{'YES' if dch > THR else 'no':>7}")
npC = sum(1 for x in resC if x[1] > THR)
emit("")
emit(f"  -> {npC} of {len(resC)} pass after clipping")
emit("")

# ---------------------------------------------------------------- why
emit("=" * 96)
emit("D. WHY THEY PASS -- and what it means")
emit("=" * 96)
emit("")
emit("  1. EXCESS NOISE.  The 5-parameter chi2/dof is the headline number.  Under")
emit("     the white-Gaussian null it should be ~1.00.  Anything well above that")
emit("     means the real errors are larger than the reported sigma, so every real")
emit("     star behaves like a stronger signal than the null assumes.")
emit("")
cd = np.array([x[3] for x in resA])
emit(f"     variant A chi2/dof : median {np.median(cd):.2f}   "
     f"range {cd.min():.2f} .. {cd.max():.2f}")
cdb = np.array([x[3] for x in resB])
emit(f"     variant B chi2/dof : median {np.median(cdb):.2f}   "
     f"range {cdb.min():.2f} .. {cdb.max():.2f}")
emit("")
emit("  2. SCAN-ANGLE SYSTEMATICS.  Real AL residuals are not white in scan angle.")
emit("     The null has no such structure, so a real star can produce a large")
emit("     dchi2 from systematics that no injected companion explains.")
emit("")

# scan-angle binned residual check for the worst source
worst = max(resA, key=lambda x: x[1])
d = worst[0]
m = d['used'] > 0.5
t, psi, pfac, y, sig = d['t'][m], d['psi'][m], d['pfac'][m], d['al'][m], d['sig'][m]
chi2, p, D = fit5(t, psi, pfac, y, sig)
r = (y - D @ p) / sig
ph = np.mod(np.degrees(psi), 360)
bins = np.arange(0, 361, 30)
idx = np.digitize(ph, bins) - 1
emit(f"     worst source {d['source_id']} (maxdchi2={worst[1]:.1f}, "
     f"G={d['gmag']:.2f}, N={len(y)})")
emit(f"     normalised residual vs scan angle (30 deg bins):")
emit("       " + "".join(f"{int(b):>4}" for b in bins[:-1]))
mean_b, rms_b, n_b = [], [], []
for b in range(len(bins) - 1):
    s = idx == b
    mean_b.append(r[s].mean() if s.sum() else np.nan)
    rms_b.append(r[s].std() if s.sum() else np.nan)
    n_b.append(int(s.sum()))
emit("       " + "".join(f"{v:>4.1f}" for v in mean_b) + "   <- mean/sigma")
emit("       " + "".join(f"{v:>4.1f}" for v in rms_b) + "   <- rms/sigma")
emit("       " + "".join(f"{v:>4d}" for v in n_b) + "   <- N")
emit("")
emit("     A flat 0.0 mean and ~1.0 rms would mean white residuals.  Deviations")
emit("     here are exactly the structure the white-Gaussian null cannot reproduce.")
emit("")

# ---------------------------------------------------------------- verdict
emit("=" * 96)
emit("E. VERDICT FOR REVIEW POINT 3")
emit("=" * 96)
emit("")
emit(f"  {npA}/{len(resA)} real companion-free stars pass dchi2>{THR:.0f} (AGIS gate)")
emit(f"  {npB}/{len(resB)} pass with no gate")
emit(f"  {npC}/{len(resC)} pass after 5-sigma clipping")
emit("")
emit("  NONE of these is a candidate.  They are reported only to answer the")
emit("  question 'does the frozen threshold survive contact with real data'.")
emit("  The answer decides whether threshold.json must be superseded by a v2")
emit("  BEFORE any hunt -- see the verdict paragraph in the summary.")
emit("")
open(OUT, 'w').write("\n".join(lin))
print(f"\nwritten: {OUT}")
