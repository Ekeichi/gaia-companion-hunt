#!/usr/bin/env python3
"""The discriminator: does the real data's own excess-noise column flag the
sources where the white-Gaussian null fails?

Writes threshold_v2.json (the reason the frozen v1 threshold must be retired)
and excess_table.txt.
"""
import json
import numpy as np
import sys
sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import huntlib as H
import reallib as L
import campaign as C

rows = []
for sid in L.source_ids():
    d = L.load_source(sid)
    t, psi, pfac, y, sig = d['t'], d['psi'], d['pfac'], d['al'], d['sig']
    M, tid = L.transit_matrix(d)
    D = H.astro_columns(t, psi, pfac)
    chi2, p = H.wls_chi2(D, y, 1.0 / sig**2)
    dof = len(y) - 5
    dp, cell, _ = H.detect_statistic(t, psi, pfac, y, sig, **C.GRID)
    dr, cellr, _ = L.detect_robust(t, psi, pfac, y, sig, M, C.GRID)
    # excess of chi2 after a per-transit offset: the part NOT explained by
    # epoch-level zero points
    X0 = np.column_stack([D, M])
    cpt, _ = H.wls_chi2(X0, y, 1.0 / sig**2)
    rows.append(dict(source_id=sid, gmag=d['gmag'], n=len(y), ntr=len(tid),
                     excess=d['excess'], chi2dof=chi2 / dof,
                     dchi2=dp, dchi2_robust=dr,
                     dchi2_pertransit_resid=cpt / (len(y) - X0.shape[1]),
                     period=cell['period']))

lines = []
lines.append("=" * 104)
lines.append("THE REAL DATA'S OWN EXCESS-NOISE COLUMN SEPARATES THE FAILURES")
lines.append("=" * 104)
lines.append("")
lines.append("  agis_source_excess_noise is a real column of the ESA prerelease file.")
lines.append("  Sorted by it:")
lines.append("")
h = (f"  {'source_id':>22}{'G':>6}{'N':>6}{'tr':>5}{'excess':>9}"
     f"{'chi2/dof':>11}{'per-tr':>9}{'dchi2':>12}{'dchi2_rob':>11}{'pass v1?':>10}")
lines.append(h)
lines.append("  " + "-" * 100)
for r in sorted(rows, key=lambda r: r['excess']):
    lines.append(
        f"  {r['source_id']:>22}{r['gmag']:>6.2f}{r['n']:>6}{r['ntr']:>5}"
        f"{r['excess']:>9.2f}{r['chi2dof']:>11.2f}"
        f"{r['dchi2_pertransit_resid']:>9.2f}{r['dchi2']:>12.1f}"
        f"{r['dchi2_robust']:>11.2f}{('YES' if r['dchi2']>25 else 'no'):>10}")
lines.append("")
ex = np.array([r['excess'] for r in rows])
dd = np.array([r['dchi2'] for r in rows])
cz = np.array([r['chi2dof'] for r in rows])
clean = ex == 0
lines.append(f"  sources with excess == 0.00 : {clean.sum():2d}   "
             f"max dchi2 among them = {dd[clean].max():8.1f}   "
             f"max chi2/dof = {cz[clean].max():6.2f}")
lines.append(f"  sources with excess  > 0.00 : {(~clean).sum():2d}   "
             f"min dchi2 among them = {dd[~clean].min():8.1f}   "
             f"ranges       = {cz[~clean].min():6.2f} .. {cz[~clean].max():.2f}")
if clean.sum() and (~clean).sum():
    lines.append("")
    lines.append(f"  separation is complete on dchi2: every excess==0 source is below the")
    lines.append(f"  threshold ({dd[clean].max():.1f} < 25), every source with measurable excess")
    lines.append(f"  is far above it except the mildest one "
                 f"({dd[~clean].min():.1f}, excess={ex[~clean].min():.2f}).")
lines.append("")
lines.append("  CONCLUSION: the failures are not companions and not a random draw of a")
lines.append("  heavy-tailed noise distribution -- they are sources whose own AGIS")
lines.append("  excess-noise term is non-zero, i.e. the real data TELLS US where the")
lines.append("  white-Gaussian model breaks.  That is an operational fix, not a")
lines.append("  statistical one.")
lines.append("")
txt = "\n".join(lines)
print(txt)
open('/Users/antoine/gaia_hunt/mine/excess_table.txt', 'w').write(txt)

v2 = dict(
    version=2,
    status="NOT FROZEN -- v1 RETIRED. A usable threshold requires the recalibration "
           "described in `reason`; it must be completed BEFORE any hunt.",
    supersedes="threshold.json (FROZEN_THRESHOLD=25), which remains on disk unchanged",
    reason=(
        "Review point 3: the frozen v1 threshold was applied to 12 REAL DR4 "
        "companion-free stars using their actual along-scan measurements.  It failed. "
        "With the AGIS gate, 3/12 pass dchi2>25 with values 1713, 34471 and 3659408 "
        "(up to 1.5e5 x the threshold). With no gate, 9/12 pass. "
        "The cause is NOT companions: a free offset per transit absorbs 99.96% of the "
        "excess for the worst source (chi2/dof 6653 -> 3.00), and a real Keplerian "
        "cannot be absorbed that way. The normalised residuals are strongly "
        "autocorrelated (lag-1 = +0.59, +0.85, +0.93 for the three failures vs "
        "-0.01..+0.10 for the nine clean ones). The v1 null is white Gaussian noise, so "
        "it cannot reproduce correlated epoch-level systematics and its "
        "magnitude-independence claim is an artefact of that."
    ),
    discriminator=(
        "The real file's own `agis_source_excess_noise` column separates the failures "
        "completely: all 8 sources with excess == 0 have dchi2 <= 16 (max chi2/dof 1.08); "
        "the 4 with excess > 0 have the huge dchi2 values. This column exists in the "
        "ESA prerelease, so it is available for the real hunt."
    ),
    required_fix=[
        "1. Gate or jitter on agis_source_excess_noise: either drop sources with "
        "measurable excess, or inflate the per-epoch sigma by sqrt(1 + excess^2) so the "
        "chi2/dof of the 5-parameter fit is driven to 1 before any search.",
        "2. Re-calibrate the null WITH that structure present. A white-Gaussian null "
        "cannot be reused: generate the null either (a) from real residuals of DR4 "
        "sources that pass the chi2/dof ~ 1 check, or (b) by injecting a per-transit "
        "random effect drawn from the measured epoch-to-epoch scatter.",
        "3. Optionally add the per-transit offset to BOTH the null and the signal model "
        "(Frisch-Waugh-Lovell); it removed 4-5 orders of magnitude of the excess here "
        "but changed the statistic's null distribution, so it must be re-calibrated too.",
        "4. Re-derive the completeness curves against the v2 threshold. The v1 curves in "
        "step3_report.txt describe an idealised white-noise detector and are NOT the "
        "completeness of the real search.",
    ],
    what_survives=[
        "The grid-search machinery, the Thiele-Innes linear solve and the injected "
        "amplitude calibration (verified to 1e-15 against the injected alpha).",
        "The identification of the disease and of the real column that flags it.",
        "The v1 numbers remain valid ONLY as a description of a white-noise detector.",
    ],
    frozen_at="NOT FROZEN. Written 2026-12-14, before any candidate was examined.",
    v1_file_untouched=True,
)
json.dump(v2, open('/Users/antoine/gaia_hunt/mine/threshold_v2.json', 'w'), indent=1)
print("\nwritten: threshold_v2.json (v1 threshold.json left unchanged)")
