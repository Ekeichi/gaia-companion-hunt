#!/usr/bin/env python3
"""Gaia DR4 TAP access (the archive answers now).

Two samples:
  KNOWN   -- published NSS two-body orbits WITH Thiele-Innes coefficients, i.e.
             the exact parametrisation of the fitter.  The known-answer set.
  NULL    -- sources with epoch astrometry and NO published companion.  The
             real null Claude asked for.

ADQL is sent to the sync endpoint; long jobs go to async.
"""
import subprocess
import sys
import time
import urllib.parse

TAP = 'https://gea.esac.esa.int/tap-server/tap'
SELF = 'https://gea.esac.esa.int/tap-server/tap/sync'


def adql(query, timeout=300, fmt='csv'):
    """Run ADQL and return the raw text body."""
    cmd = ['curl', '-sS', '-L', '-m', str(timeout), '-G', SELF,
           '--data-urlencode', 'REQUEST=doQuery',
           '--data-urlencode', 'LANG=ADQL',
           '--data-urlencode', f'FORMAT={fmt}',
           '--data-urlencode', 'QUERY=' + query]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       timeout=timeout + 60)
    return r.stdout


def scalar(query, timeout=300):
    t = adql(query, timeout).strip()
    lines = [l for l in t.splitlines() if l.strip()]
    if len(lines) < 2:
        return None
    return lines[1].strip()


KNOWN_COLS = """source_id, ra, dec, phot_g_mean_mag, phot_bp_mean_mag,
       phot_rp_mean_mag, parallax, parallax_error, ruwe,
       astrometric_gof_al, astrometric_chi2_al, astrometric_excess_noise,
       non_single_star,
       solution_type, period, eccentricity, semi_major_axis,
       t_periastron, arg_periastron, pos_ascending_node, inclination,
       a_thiele_innes, b_thiele_innes, f_thiele_innes, g_thiele_innes,
       significance, astrometric_jitter, goodness_of_fit""".replace('\n', ' ')


def known_query(limit=500, gmax=13.0, pmin=30.0, pmax=3000.0,
                types=('Orbital', 'OrbitalAlternative', 'AstroSpectroSB1')):
    tl = ", ".join(f"'{t}'" for t in types)
    return f"""
SELECT TOP {int(limit)} {KNOWN_COLS}
FROM gaiadr4.nss_two_body_orbit
JOIN gaiadr4.gaia_source USING (source_id)
WHERE a_thiele_innes IS NOT NULL
  AND b_thiele_innes IS NOT NULL
  AND f_thiele_innes IS NOT NULL
  AND g_thiele_innes IS NOT NULL
  AND period IS NOT NULL
  AND eccentricity IS NOT NULL
  AND period BETWEEN {pmin} AND {pmax}
  AND phot_g_mean_mag < {gmax}
  AND solution_type IN ({tl})
ORDER BY phot_g_mean_mag"""


def known_count(gmax=13.0, pmin=30.0, pmax=3000.0,
                types=('Orbital', 'OrbitalAlternative', 'AstroSpectroSB1')):
    tl = ", ".join(f"'{t}'" for t in types)
    return scalar(f"""
SELECT COUNT(*) AS n
FROM gaiadr4.nss_two_body_orbit
JOIN gaiadr4.gaia_source USING (source_id)
WHERE a_thiele_innes IS NOT NULL AND b_thiele_innes IS NOT NULL
  AND f_thiele_innes IS NOT NULL AND g_thiele_innes IS NOT NULL
  AND phot_g_mean_mag < {gmax}
  AND period BETWEEN {pmin} AND {pmax}
  AND solution_type IN ({tl})""")


if __name__ == '__main__':
    print("probing archive ...", flush=True)
    print("  nss_two_body_orbit total :",
          scalar("SELECT COUNT(*) AS n FROM gaiadr4.nss_two_body_orbit"),
          flush=True)
    for g in (11.0, 12.0, 13.0, 14.0):
        t0 = time.time()
        n = known_count(gmax=g)
        print(f"  KNOWN  G<{g:<4} P 30-3000 d : {n:>8}   "
              f"({time.time()-t0:.0f}s)", flush=True)
    print("  null candidates (gof_al>25, G 11-15) :",
          scalar("""SELECT COUNT(*) AS n FROM gaiadr4.gaia_source gs
                    JOIN gaiadr4.all_source_flags f USING (source_id)
                    WHERE f.has_epoch_astrometry='true'
                      AND gs.phot_g_mean_mag BETWEEN 11 AND 15
                      AND gs.astrometric_gof_al > 25""", timeout=600),
          flush=True)
