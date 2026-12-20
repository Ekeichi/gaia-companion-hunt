# Gaia DR4: searching for companions in epoch astrometry

A search for Keplerian orbits in the Gaia DR4 epoch astrometry (giant planets, brown dwarfs,
low-mass stars), and a look at companions that are too massive for their light in the orbits
published by ESA.

## Results (19 December 2026)

- **HD 245040 (TYC 709-757-1), a hierarchical triple, new to our knowledge.** A K giant orbits a
  1.19-day eclipsing binary every 857 days. The eclipse times follow the light-travel delay
  predicted by the Gaia orbit, which gives dynamical masses (1.98 ± 0.15 and 2.29 ± 0.08 M☉).
  Dossier and RNAAS note: [`step4_nss/dossiers/3340706106353944576/`](step4_nss/dossiers/3340706106353944576/);
  preprint: [doi:10.5281/zenodo.25422486](https://doi.org/10.5281/zenodo.25422486).
- **Hierarchical triples among Gaia DR4 eclipsing binaries, from TESS eclipse timing.** Every eclipsing binary with a
  much longer Gaia DR4 orbit (16,741 pairings) was tested for the light-travel delay that its own Gaia orbit predicts,
  with all elements fixed. 426 systems pass (at most 10 % false alarms, measured with wrong orbits); 153 form a
  validated tier (robust and orbit-specific, about 1 % false alarms). A threshold-free rank test shows that at least
  29 % of the fitted systems with five or more eclipse times (about 1,300) carry the predicted delay curve. For three Kepler triples, the DR4 orbit and
  the TESS amplitude predict the delays Kepler measured a decade earlier. Outer orbits around eclipsing binaries are
  also preferentially edge-on, most strongly in compact systems, which points to low mutual inclinations.
  Paper, catalogue and figures: [`step4_nss/triples_paper/`](step4_nss/triples_paper/); pipeline: `step4_nss/triples.py`;
  preprint: [doi:10.5281/zenodo.25456684](https://doi.org/10.5281/zenodo.25456684).
- **Pre-registered search** of 15,067 stars: 1048 candidates above the frozen threshold, 188 without
  a flag, 179 that pass the vetting tests. None has an orbit in Gaia DR4; 17 have one in DR3, 16 of
  them at the same period. That leaves 162 orbits absent from the Gaia catalogues, to be treated as
  **candidates** (`step3_dr4/hunt/vet_summary.csv`, `published_orbits.csv`).
- **Blind validation** on 800 orbits published in Gaia DR4: period recovered within 1 % for 77.5 %
  of them, within 5 % for 93.2 %, within 10 % for 98.0 % (`step3_dr4/validation_report.txt`).
- **Gaia BH3**: the published solution is reproduced with an independent fitter
  (`step1-2_gaia_bh3/`).

## Installation

```sh
./setup.sh                                          # Python 3.11 (uv), pinned packages, third-party repos in vendor/
cd step3_dr4 && ../.venv/bin/python test_suite.py   # should print ALL TESTS PASSED
```

Requirements: [uv](https://docs.astral.sh/uv/), git, curl. `setup.sh` clones, at pinned commits,
ExoPlanetLab (GPL-3.0, reads the DR4 epochs), epochalypse (ESA pre-release of 12 sources, used by
the tests) and `esa/gaia-bhthree` (BH3 data). Machine-specific paths live in `step3_dr4/paths.py`;
`GAIA_HUNT_DATA=/some/dir` moves `vendor/` and `data/`.

## Usage

**Search** (`step3_dr4/`):

```sh
W=8 ./night.sh          # pass 1; ./night.sh pass2 runs pass 2 with the same threshold
```

In order: a null sample (ordinary stars) and a hunt sample (stars the single-star model fits
poorly), epoch download, search of the null, injections, threshold freeze, search of the hunt
sample, candidates, then `summary.py` (`vet.py` on every unflagged candidate, cross-match with the
orbits published in DR3 and DR4). The protocol is fixed in `preregistration.json` before any search
of the hunt sample; `hunt.py` refuses to run if the SHA-256 hash of `dr4lib.py` or `hunt.py` no
longer matches.

**Validation**: `dr4_fetch.py` (published orbits and their epochs), then
`validate.py scan <n> <workers>` and `validate.py report`.

**Published orbits** (`step4_nss/`): `shortlist.py` looks for massive dark companions in
`nss_two_body_orbit` + `nss_masses`; `photocentre.py` compares the photocentre orbit with the
spectroscopic orbit to separate dark from luminous companions.

## Method

- **Residuals.** The DR4 single-star model has 6 parameters (5 astrometric + pseudo-colour). The
  residuals are r = (I − H) d, so the orbit columns are projected by the same operator before the
  fit. With 5 parameters and no projection, the search drifted to e ≈ 0.945 and recovered only
  0.5 % of the published orbits.
- **Search.** Period grid uniform in frequency (at least 5 points per peak width), eccentricity and
  mean anomaly refined by golden-section search, weighted least squares on the 4 Thiele-Innes
  constants.
- **Statistic.** F = Δχ² / s_tr, where s_tr is the reduced χ² of the transit-averaged residuals
  after the orbit: F does not depend on underestimated noise, even if correlated within a transit.
  Thresholds from 6203 null stars: "candidat" F > 716.7 (false-positive rate 10⁻³), "fort"
  F > 1701.3.
- **Flags, not cuts**: scan-angle signal, period close to the data span, scanning-law alias,
  eccentricity at the grid edge, high reduced χ².
- **Pitfalls**: a free offset per transit absorbs any orbit (99.998 % of an injected BH3-like
  orbit). Filtering on `astrometric_excess_noise` removes precisely the stars with companions.

`dr4lib.py`, `hunt.py`, `preregistration.json` and the files they write are kept in French as
they were: the pre-registration freezes the hashes of the code and the threshold was frozen with
these labels. The hunt tiers are "candidat" (candidate) and "fort" (strong); the flags in
`hunt/candidates.csv` read:

| flag | meaning |
|---|---|
| `P > 0,8 x durée des données` | period longer than 0.8 × the data span |
| `alias loi de balayage` | scanning-law alias |
| `signal en angle de balayage` | signal in scan angle alone |
| `e au bord` | eccentricity at the grid edge |
| `chi2/ddl après > 3` | reduced χ² > 3 after the orbit |
| `P < 40 j` | period shorter than 40 days |

## Data

The epoch astrometry is not in TAP. `dr4_fetch.py` reads the Parquet golden sample on the ESA CDN
first (`Golden_sample/EpochAstrometryGoldenSample`, every source with G < 16, partial HTTP reads),
then the DataLink service for the rest. Both give bit-identical residuals (585 sources tested). DR4
naming pitfalls: `non_single_star` and `has_epoch_astrometry` are in `all_source_flags`,
`astrometric_duplicate_source_id` in `all_source_astrometry`.

## Layout

```
setup.sh, requirements.txt
step1-2_gaia_bh3/    Gaia BH3 reproduction (bh3_fitter.py, step2_final.py, final_table.py)
step3_dr4/
  paths.py           machine-specific paths
  dr4lib.py          DR4 residuals, projection, orbit search
  dr4_fetch.py       TAP queries and epoch download
  hunt.py            search: samples, search, injections, threshold, candidates
  vet.py, summary.py candidate vetting, cross-match with DR3/DR4
  night.sh           full search run
  preregistration.json, test_suite.py, validate.py
  hunt/              search results
step4_nss/
  shortlist.py, photocentre.py
  triples.py         triple search: select, TESS timing, light-travel fit, null test, catalogue
  triples_results/   catalogue and eclipse times of the 475 timing detections
  triples_paper/     paper (paper.tex, numbers.tex written by stats.py), stats.py (every number, table and
                     public file, including the Gaia archive queries), figs.py, triples_catalog.csv,
                     ltte_all_fits.csv, timing_all.csv.gz
  dossiers/          one folder per system studied in detail
```

## Limitations

The search outputs are candidates, not discoveries: individual vetting is required. The nominal
false-positive rate is a floor for the hunt sample, whose stars fit the single-star model worse than
the null stars do. For periods longer than the data span, eccentricity and orbit size are
degenerate.

## Prior work

ExoPlanetLab (Hobbs 2026, arXiv:2611.13770) treats the DR4 astrometry the same way and served as
the reference for the DataLink recipe and the (I − H) projection. For dark companions, the GAMS DR4
catalogue (Shahaf, Hallakoun et al. 2026, arXiv:2612.15890) is the reference cross-match.

## License

Code under the MIT license. Gaia data: credit "ESA/Gaia/DPAC". ExoPlanetLab (GPL-3.0) is not
redistributed here.
