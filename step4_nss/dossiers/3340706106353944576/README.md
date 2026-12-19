# HD 245040: a giant in orbit with an eclipsing binary (triple system)

Gaia DR4 3340706106353944576 · HD 245040 · BD+11 859 · TYC 709-757-1 · TIC 436009284 ·
2MASS J05343228+1141337 · RA 83.6345°, Dec +11.6927° · G = 9.3, K giant (Teff ≈ 4500 K, log g ≈ 2.2; HD type K5), ≈ 815-860 pc.

Found on 19 December 2026 by `step4_nss/photocentre.py` as a false "compact companion" candidate: the
giant's companion was too massive for an ordinary star, yet almost invisible.
The analysis was redone from four independent angles (photometry, dynamics, physics,
catalogues), then audited separately (`skeptic/`).

## Established

- **Outer orbit** (already published as an SB1 in Gaia DR3; AstroSpectroSB1 in DR4):
  P = 857.5 d, e = 0.29, i = 87.7°, K1 = 20.4 km/s, f(M) = 0.66 M☉.
- **Inner eclipsing binary**, P = 1.18571409 ± 0.00000011 d. It is present in every usable TESS
  sector from 2018 to 2026 (S6, S71, S72, S98, S1751). The depths, diluted by the giant, are
  6976 ppm (primary) and 4052 ppm (secondary), a ratio of 0.58.
- **The signal does come from this star.** The TESS difference images are centred on the target.
  No Gaia neighbour can produce these eclipses (it would need a depth above 113%). The eclipses
  are also detected in the Gaia DR4 G, BP and RP epochs at the TESS ephemeris
  (p < 2.5×10⁻⁴), hence within ~1″.
- **The binary orbits the giant.** The eclipse times follow the light-travel-time effect
  predicted by the Gaia orbit: A = M1/M2 = 0.845 ± 0.027 (bootstrap 95%: 0.78-0.88). χ² = 168/164,
  against 1156/165 for a linear ephemeris; ΔBIC = 90. With errors inflated per sector from the
  scatter about a linear fit of that sector alone (no model assumed, `dynamics/model_free_errors.py`):
  A = 0.845 ± 0.028, χ² = 156/164 against 1084/165, ΔBIC = 84. The skeptic audit, done independently, finds
  the same result.
- **Dynamical masses, without a stellar model**: giant M1 ≈ 1.9-2.0 M☉, inner pair M2 ≈
  2.25-2.29 M☉. A single 2.25 M☉ star would be too luminous, since the pair supplies only
  ~2.5% of the G light. The two stars differ: the eclipses favour a pair of about 1.3 + 1.0 M☉
  (temperature ratio ≈ 0.88, i_in ≈ 80-83°); absolute temperatures are poorly constrained. The ages agree at around 1.2-1.6 Gyr.
- The triple is **dynamically stable**. The source is also **detected in X-rays** by eROSITA
  (eRASS:3, L_X ≈ 2×10³⁰ erg/s).

## Probable, not demonstrated

- **Occultation of the binary by the giant** in TESS S98 (November 2025). Five consecutive
  eclipses are missing (BTJD 3992.52 → 3994.89), and no shifted eclipse is found. The flux
  rises by +1.1% at egress, with a nominal background and a fixed centroid. All of this falls within ~1σ
  of the predicted conjunction (impact parameter 18.8 R☉ < R★ ≈ 23 R☉, P = 0.85). Ingress is not
  observed (scattered light) and the flux drop depends on the pipeline. If the occultation is confirmed,
  this would be a **triply eclipsing triple** with a giant tertiary. The closest analogue is TIC 295741342
  (Powell et al. 2026, arXiv:2605.20080): a 4.75-d binary on a 412.8-d orbit around a giant, whose
  occultation was observed in TESS Sector 33. Longer outer periods exist among triply eclipsing triples
  (KIC 6543674, ≈1100 d, Kepler; Masuda et al. 2015), so no record is claimed.
- **Novelty.** Neither the eclipses nor the triple nature appear in VSX, GCVS, ZTF, ATLAS,
  ASAS-SN, KELT (classified as non-variable), Gaia DR3/DR4 vari, Prša et al. 2022, Kostov et al. 2025
  (TESS 10k), Tokovinin MSC, WDS, SB9, the LAMOST triples, Czavalinga et al. 2023, the December 2026
  DR4 papers we read, nor on the web. On 19 December: arXiv (titles and abstracts, 6 names including
  the Gaia identifier) returns 0 results, against 113 for the control HD 209458. ADS/SciX full text
  (`full:` on the 5 names) returns 0 results, whereas the control `full:"HD 209458"` returns
  many. SIMBAD (Harvard mirror, data as of 14 October 2026) knows the star as TYC 709-757-1,
  classified as a spectroscopic binary, with a single reference: Gaia Collaboration, Arenou et al. 2023
  (the DR3 SB1 orbit); its only variability entry is that orbit (type SB1, P = 857.107 d, from the
  Gaia DR3 NSS catalogue). It mentions neither the eclipses nor the triple, and does not link the name
  HD 245040, which comes from the Tycho-2/HD identification of Fabricius et al. 2002 (VizieR IV/25).
  **New to our knowledge.**

## Predictions

- Occultations of the binary by the giant: **20 March 2028**, 27 July 2030 (unobservable),
  1 December 2032. Window of ± 5 d until the S98 event is confirmed.
- Transit of the binary across the giant: 17 January 2029 (grazing).
- TESS will not observe the 2028 occultation according to the published pointings.

## What would settle it

1. **High-resolution spectroscopy**, ideally in the blue, where the pair contributes ~8% of the
   B-band light. Expected: the lines of a rapidly rotating F star (v sin i ≈ 40-70 km/s,
   K ≈ 115 and 150 km/s for the two components) and a systemic velocity of the pair in antiphase with the giant.
2. **Multiband ground-based photometry of the eclipses** (V ≈ 9.9): depth ~2-3% in B against ~0.7%
   in I.
3. **Eclipse times in 2027-2028**, at another phase of the outer orbit (expected O−C ≈ +8 min).
4. Follow the March 2028 occultation in full.

## For the RNAAS version (January 2027)

- Done in note.tex: G1010 (Tanikawa et al. 2026, arXiv:2601.21125) cited; components named
  (A, B = Ba + Bb).
- Mention the Zenodo preprint (doi:10.5281/zenodo.25422486).

## Files

- `photometry/`: eclipses in TESS (light curves, difference images, neighbours), Gaia epoch
  photometry, search for the occultation in S98.
- `dynamics/`: eclipse times, light-travel-time effect, masses, conjunction dates.
- `physics/`: three-component SED, eclipsing-binary model, ages, predictions.
- `novelty/`: catalogues and databases consulted.
- `skeptic/`: independent audit.
- `rnaas/`: research note (text, figure, PDF).

The raw TESS and Gaia data are not version-controlled: the scripts read them from
`data/hd245040/` at the repository root (or from `$C3340`).
