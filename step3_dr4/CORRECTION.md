# Correction to the Step 3 report

Written after the external review. Two of my three "false positives" were real
published companions, and the test I used to dismiss them destroys real orbits.
This file records the error, the evidence, and the corrected reasoning, point by
point against the review.

---

## 0. The error, stated plainly

I ran a "decisive test" — add a free offset per transit to both models — and
concluded "the excess vanishes, so it is epoch-level systematics, not a
companion."

That test is invalid, and the conclusion was backwards.

A transit lasts seconds. An orbit takes months to years. So the orbital
displacement is **constant within a transit** and is therefore **exactly what a
free per-transit offset absorbs**. The test does not separate systematics from
orbits; it removes orbits.

Proof, on a *known* orbit. I injected the Gaia BH3 orbit (P = 4235.86 d,
e = 0.7282, a1 = 27.304 mas — the parameters my own Step 2 fitter recovered)
into a clean template, then compared the two statistics:

| template | plain dchi2 | with per-transit offset | removed |
|---|---|---|---|
| G = 13.97 | 579,197.5 | 10.93 | **99.9981 %** |
| G = 20.46 | 331.6 | 13.02 | **96.0740 %** |

So the statistic I called "decisive" erases > 96 % of a real, known,
27-mas-amplitude orbit. It could never have returned anything but "no
companion".

I then used that null result to explain away a source that is Gaia BH3.

---

## 1. The 12 prerelease sources are a known-answer set, not a null

Confirmed against the ESA notebook in `~/gaia_bh3`:

* the notebook contains `source_id = 4318465066420528000`
* that is exactly the source I reported as my worst "false positive"
  (G = 11.23, chi2/dof = 6652.7, max dchi2 = 3,659,408)

Confirmed against coordinates:

* source `3937211745905473024` sits at RA 198.07929, Dec +17.51712, G = 7.15.
  HD 114762 is at RA 198.079, Dec +17.517, V = 7.30 (G ~ 7.1). Same object.
  HD 114762 b is a published ~11 M_Jup companion with P = 83.9 d.

So **2 of the 3 sources my frozen threshold flagged are real published
companions**, and both times I explained the detection away:

| source | identity | my verdict | truth |
|---|---|---|---|
| 4318465066420528000 | **Gaia BH3** | "systematics" | published black hole, P = 4236 d |
| 3937211745905473024 | **HD 114762** | "systematics" | published 11 M_Jup companion, P = 83.9 d |
| 1457486023639239296 | unconfirmed (G = 11.91, RA 209.51, Dec +31.70) | "systematics" | **unknown** |

I could not resolve the third: CDS/SIMBAD/VizieR are unreachable from this
machine right now (SIMBAD returns "Page unavailable - CDS", VizieR TAP times
out) and the Gaia archive returns "temporarily unavailable". It is recorded as
unconfirmed, not as a detection and not as a rejection.

**Consequence, accepted:** a sample that is 2/12 known companions cannot measure
a false-positive rate. My "3 of 12 pass = 25 % FPR" statement is withdrawn. What
the sample can do is test detection, and on that test the frozen v1 threshold
performed **2 for 2** on the published companions in it.

---

## 2. Excess noise: units, and why filtering on it is wrong

From the VOTable itself:

```
agis_source_excess_noise   unit=mas   "the unscaled AGIS Source Excess Noise"
```

* It is in **mas**, per **source** (constant within a source), not a fraction.
  My proposed `sigma_eff = sigma * sqrt(1 + excess^2)` was dimensionally
  nonsense and is withdrawn.
* Values across the 12: 0.000 (x8), 0.119, 0.619, 1.227, **6.583**.
* **Gaia BH3 holds the largest value, 6.583 mas.**

So a gate on it drops Gaia BH3 first. And the reason is not coincidental: an
unmodelled companion inflates the source's excess noise, so the column is partly
a *signal*, not a contaminant. Both my proposed fixes (gate, or inflate) were
wrong.

---

## 3. Intra-transit correlation: the correct random-effect treatment

Model, as the review specified — one shared term per transit, not a free offset:

```
y_ij = m(t_i) + s_i + e_ij ,   s_i ~ N(0, tau^2)   (shared per transit)
                               e_ij ~ N(0, sigma^2) (per CCD)
```

Because `m` is effectively constant inside a transit:

* scatter of the ~9 CCD values about their transit mean -> `sigma_hat`
* scatter of the transit means about the fitted model -> `v = tau^2 + sigma_hat^2/n_ccd`
* therefore `tau_hat^2 = v - sigma_hat^2/n_ccd`

Results for all 12 (full table in `intratransit_report.txt`):

| source_id | G | sig_hat/sig | **tau/sig** | n_eff | excess |
|---|---|---|---|---|---|
| 4181040337841125632 | 8.97 | 0.98 | 0.11 | 9.02 | 0.00 |
| 435469040545191680 | 13.97 | 1.06 | 0.19 | 7.61 | 0.00 |
| 2309425390592896 | 14.01 | 1.04 | 0.00 | 8.28 | 0.00 |
| 20694084440761600 | 14.05 | 1.04 | 0.21 | 7.90 | 0.00 |
| 1663617687609809280 | 14.26 | 1.05 | 0.14 | 7.76 | 0.00 |
| 3926186255616949504 | 18.97 | 1.01 | 0.22 | 7.98 | 0.00 |
| 2237987199365376 | 19.75 | 1.11 | 0.00 | 7.15 | 0.00 |
| 60730287810150016 | 20.46 | 1.17 | 0.00 | 6.50 | 0.00 |
| 10973744521070720 | 19.89 | 1.10 | 0.11 | 7.20 | 0.62 |
| 3937211745905473024 | 7.15 | 3.02 | 10.03 | 0.08 | 1.23 |
| 1457486023639239296 | 11.91 | 1.19 | 1.47 | 2.47 | 0.12 |
| **4318465066420528000** | 11.23 | 1.63 | **80.91** | **0.00** | 6.58 |

Two separate conclusions, and they must not be merged:

**(a) For the 9 sources with no published companion, the white-noise model is
nearly right.** `tau/sigma` = 0.00-0.22, `n_eff` = 6.5-9.0 against `n_ccd` = 8.8.
The sensitivity is therefore overstated by only `sqrt(8.8/7.78)` = **1.06x**.
That is a real but small correction, and it is the number the review asked for.

**(b) For Gaia BH3, `n_eff = 0.00`.** Essentially all of its variance lives in
the *between-transit* channel (`tau/sigma` = 80.9), with almost none within a
transit. A coherent, months-long displacement that is constant inside each
transit IS the signature of an orbit. The same decomposition that I used to
dismiss it is the cleanest evidence that it is real.

So the white-noise sensitivity is not badly overstated for a clean sample; it is
simply inapplicable to the sources that carry a signal, which is the opposite of
what a detection threshold needs.

---

## 4. What the review asked that I cannot do yet

**Point 5 — build the real null from many DR4 stars with epoch astrometry.**
Blocked. Gaia DR4 is not public; the only real epoch astrometry on this machine
is the 12-source prerelease, which per point 1 is a known-answer set. There is no
sample here from which to build a real null. This is the gating item, and it
needs either the DR4 release or a delivered epoch-astrometry sample. Until it
exists, no threshold can legitimately be frozen for real data.

---

## 5. Status ledger

| item | status |
|---|---|
| per-transit offset as a "companion test" | **retracted, invalid, destroys orbits** |
| "3/12 real stars fail = 25 % FPR" | **withdrawn** (known-answer set, not a null) |
| excess-noise gate / inflation as a fix | **withdrawn** (drops BH3; units are mas) |
| v1 frozen threshold applicability on real data | **unknown** — cannot be assessed without a real null (point 5) |
| white-noise sensitivity (50 % at dchi2 ~ 13) | valid for a white-noise detector; overstated by ~1.06x by the measured intra-transit sharing for clean sources |
| grid search, Thiele-Innes solve, injected-alpha calibration | unaffected; verified to 1e-15 |
| detection performance on the known-answer sample | **2/2 published companions recovered** (BH3, HD 114762); 1 unconfirmed |
| 10,008-null run | white-noise only, explicitly labelled; it does NOT calibrate real data |

## 6. The gap, stated the way the review stated it

The pipeline appears to work on a real black hole: the frozen threshold
recovered Gaia BH3 and HD 114762 from real DR4 epoch astrometry without being
told what to look for. The remaining problem is not the search — it is an error
model that handles correlated CCD measurements **without hiding orbits**. That
is the whole of the remaining work, and the random-effect model in section 3 is
the starting point, not a free offset per transit.
