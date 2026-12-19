"""Fetch the real Gaia DR3 parameters of the 12 prerelease sources.

Only used to give the injection template realistic parallax / proper motion /
mass. Falls back with a clear message if the archive is unreachable.
"""
import json
from paths import HERE  # noqa: E402
import sys

SRC = [2237987199365376, 2309425390592896, 10973744521070720, 20694084440761600,
       60730287810150016, 435469040545191680, 1457486023639239296,
       1663617687609809280, 3926186255616949504, 3937211745905473024,
       4181040337841125632, 4318465066420528000]

OUT = f'{HERE}/prerelease_stars.json'

try:
    from astroquery.gaia import Gaia
    import warnings
    warnings.filterwarnings('ignore')
    q = ("SELECT source_id, ra, dec, parallax, parallax_error, pmra, pmdec, "
         "phot_g_mean_mag, bp_rp, astrometric_n_good_obs_al, "
         "astrometric_matched_transits, astrometric_params_solved, "
         "ruwe, non_single_star "
         f"FROM gaiadr3.gaia_source WHERE source_id IN {tuple(int(s) for s in SRC)}")
    job = Gaia.launch_job_async(q)
    tab = job.get_results()
    rows = tab.to_pandas().to_dict(orient='records')
    json.dump(rows, open(OUT, 'w'), indent=1, default=str)
    print(f"OK: {len(rows)} sources -> {OUT}")
    for r in rows:
        print(f"  {int(r['source_id']):>22}  G={r['phot_g_mean_mag']:.2f}  "
              f"plx={r['parallax']:.4f}+-{r['parallax_error']:.5f}  "
              f"pm=({r['pmra']:.2f},{r['pmdec']:.2f})  ruwe={r['ruwe']:.3f}  "
              f"nss={r['non_single_star']}")
except Exception as e:
    print(f"FAILED ({type(e).__name__}: {e})", file=sys.stderr)
    sys.exit(1)
