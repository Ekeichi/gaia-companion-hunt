# PM I00391+0017: an M dwarf at 82 pc with a 2.9-year orbit (brown-dwarf candidate, doubtful)

Gaia DR4 2543287600409224192 · 2MASS J00391111+0017388 · PM I00391+0017 · RA 9.7967°, Dec +0.2942° ·
G = 14.98, BP-RP = 2.86, M3.5-4 dwarf, ≈ 82 pc.

Found by the pre-registered hunt (pass 1, `step3_dr4/hunt.py`): F = 1430 ("candidate" tier),
no flags. Analysed, then audited separately (`skeptic/`); both conclude "doubtful candidate".
Scripts and outputs are in this folder.

## Established

- **The orbit is real and new.** Independent refit: P = 1071 (+8/−7) d, Δχ² = 7022. All competing
  models do much worse: acceleration only Δχ² 337, acceleration + jerk 1996, orbit longer than the
  time span −2976 relative to the orbit, scan angle only 2588 (only +12 once the orbit is
  fitted).
- The RUWE and the excess noise are explained by the orbit. The acceleration published in Gaia DR3
  (Acceleration7) is recovered in direction and, to within 10%, in magnitude. This is not an
  independent confirmation: the DR3 epochs are included in the DR4 ones.
- No published orbit or companion. Absent from GAMS DR4, the DR4 NSS tables, WDS, SB9,
  VSX, GCVS and ORB6. It appears in the lists of accelerating stars (Whiting et al. 2023), without an orbit.
  SIMBAD was unavailable on 19 December.

## Why "doubtful" as a brown dwarf

- **Eccentricity and orbit size are degenerate.** Neither periastron (2014.83 and 2017.77) is
  sampled: e = 0.58-0.97 and a0 = 1.8-4.8 mas. If the companion is dark, M2 = 49-66 M_Jup
  at the median, but 41-117 M_Jup at 95%.
- **The primary is too bright and too red for a single star**: about 1 mag above the
  empirical main sequence at its colour, which puts it in the 1-5% tail. A pair of
  M dwarfs (M1 ≈ 0.28-0.29, M2 ≈ 0.20 M☉, q ≈ 0.7) reproduces both a0 and most of
  the photometric offset.
- Estimate: P(brown dwarf) ≈ 10-20%, probably less with a realistic multiplicity prior. The
  most likely scenario is an **M-dwarf binary whose orbit was unknown**.

## What would settle it

1. **One or two high-resolution red or near-infrared spectra** (CARMENES, SPIRou, IRD,
   MAROON-X; J = 12.0). If the companion is luminous: an SB2 system with a flux ratio ≈ 0.4-0.5,
   K1 ≈ 9-15 km/s and K2 ≈ 14-21 km/s. If it is dark: single-lined spectrum.
2. **Radial-velocity monitoring from 2027 to 2029.** For a dark companion, K1 = 2-6 km/s. Next
   periastron in **2029.49 ± 0.10**.
