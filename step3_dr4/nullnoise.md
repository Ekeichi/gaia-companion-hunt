# How the null "noise" was actually generated

Written 2026-12-14 in response to review point 1.  This is the honest version;
an earlier summary called these datasets "real", which was wrong.

## Per item, what is real and what is simulated

| element | real or simulated | source |
|---|---|---|
| observation times `t` | **REAL** | ESA Gaia DR4 prerelease VOTable (`obs_time_tcb`, ns since 2455197.5) |
| scan angles `psi` | **REAL** | same, `scan_pos_angle` |
| parallax factors | **REAL** | same, `parallax_factor_al` |
| per-epoch sigma | **REAL** | same, `centroid_pos_error_al` (per CCD, 10 per transit) |
| number/pattern of epochs | **REAL** | 462-824 CCD measurements per source, 54-93 transits |
| **astrometric signal** (5-param) | **SIMULATED** | my own fiducial values: parallax=2 mas, pm=(20,-15) mas/yr |
| **noise realisation** | **SIMULATED** | `sigma * (1 + 0.1*N(0,1)) * N(0,1)` from `numpy.random.default_rng` |
| **the real `centroid_pos_al` values** | **NOT USED** | available in the VOTable but deliberately ignored |

## The exact noise recipe (verbatim from huntlib.add_noise)

```python
def add_noise(al_signal, template, seed):
    sigma = template['sigma']                 # REAL per-epoch sigma, mas
    rng = np.random.default_rng(seed)
    jitter = 1.0 + 0.1 * rng.standard_normal(len(sigma))   # epochalypse NOISE_JITTER_FRAC
    return al_signal + sigma * jitter * rng.standard_normal(len(sigma)), sigma * jitter
```

So the noise is **independent Gaussian, per measurement, with the real reported
sigma, times a 10% multiplicative jitter that is itself Gaussian**.  The
signature of the random stream is:

    seed = SEED0 + 1_000_000 + tpl*100_000 + k        (for the k-th null of template tpl)

and the astrometric signal is added first, noise second.

## What this does NOT contain  (the reason the review point matters)

1. **No correlated systematics.** Real Gaia AL residuals are not white; they have
   along-scan / calibration structure.  White noise makes the search grid look
   cleaner than it is, which biases the threshold LOW.
2. **No real outliers.** Real epoch astrometry has cosmic rays, blending, gate
   changes, attitude glitches.  None of that is in the model.
3. **No excess noise.** `agis_source_excess_noise` -- a real column in the
   prerelease file -- is ignored.  Sources with excess noise will have a HIGHER
   false-positive rate than the null predicts.
4. **The real 5-parameter signal is replaced by fiducial values.** This is
   harmless (all five are absorbed by the 5-parameter fit, so the null
   distribution of a chi2 DIFFERENCE is invariant to them) but it should be said.

## Consequence

The 10,000-null calibration measures the FPR of the **statistic under white
Gaussian noise with the real sigma**.  It does not by itself measure the FPR on
real data.  Point 3 of the review (run the frozen threshold on real DR4
prerelease stars) is the check that actually tests this, and it is reported
separately in realdata.md.
