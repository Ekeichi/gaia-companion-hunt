#!/usr/bin/env python3
"""Async (UWS) TAP access to the Gaia DR4 archive.

The sync endpoint aborts at ~60 s, and the queries we need join
all_source_flags (2.79e9 rows).  So: submit, poll the phase, then pull the
result.  Standard TAP/UWS.

Usage:
    dr4_async.py run  <sql-file|->  <out.csv>
    dr4_async.py quote "<sql>"
"""
import os
import re
import subprocess
import sys
import time

BASE = 'https://gea.esac.esa.int/tap-server/tap'
ASYNC = BASE + '/async'


def _curl(args, timeout=120):
    return subprocess.run(['curl', '-sS', '-L', '-m', str(timeout)] + args,
                          capture_output=True, text=True, timeout=timeout + 40)


def submit(query, fmt='csv'):
    r = _curl(['-D', '-', '-o', '/dev/null', '-X', 'POST', ASYNC,
               '--data-urlencode', 'REQUEST=doQuery',
               '--data-urlencode', 'LANG=ADQL',
               '--data-urlencode', f'FORMAT={fmt}',
               '--data-urlencode', 'QUERY=' + query], timeout=90)
    m = re.search(r'[Ll]ocation:\s*(\S+)', r.stdout)
    if not m:
        raise RuntimeError('no Location header:\n' + r.stdout[:800])
    return m.group(1).strip()


def phase(job):
    r = _curl([job + '/phase'], timeout=60)
    return r.stdout.strip()


def wait(job, timeout=3600, poll=5):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        p = phase(job)
        if p != last:
            print(f'    phase={p}  ({time.time()-t0:.0f}s)', flush=True)
            last = p
        if p in ('COMPLETED', 'ERROR', 'ABORTED', 'UNKNOWN'):
            return p
        time.sleep(poll)
    return 'TIMEOUT'


def result(job, out_path, timeout=900):
    r = _curl([job + '/results/result', '-o', out_path], timeout=timeout)
    return os.path.getsize(out_path) if os.path.exists(out_path) else 0


def run(query, out_path, fmt='csv', timeout=3600):
    job = submit(query, fmt)
    print('  job:', job, flush=True)
    p = wait(job, timeout=timeout)
    print('  final phase:', p, flush=True)
    if p != 'COMPLETED':
        err = _curl([job + '/error'], timeout=60).stdout
        print('  ERROR:', err[:600])
        return False
    n = result(job, out_path)
    print(f'  wrote {n} bytes -> {out_path}', flush=True)
    return True


NULL_SQL = """
SELECT TOP {n} gs.source_id, gs.ra, gs.dec, gs.phot_g_mean_mag,
       gs.parallax, gs.ruwe, gs.astrometric_gof_al,
       gs.astrometric_excess_noise, gs.astrometric_chi2_al,
       gs.astrometric_n_good_obs_al
FROM gaiadr4.gaia_source AS gs
JOIN gaiadr4.all_source_flags AS fl ON fl.source_id = gs.source_id
WHERE fl.has_epoch_astrometry = 'true'
  AND fl.non_single_star = 0
  AND gs.phot_g_mean_mag BETWEEN {g1} AND {g2}
  AND gs.astrometric_gof_al > {gof}
  AND gs.parallax_over_error > 5
  AND gs.ruwe < 1.6
ORDER BY gs.phot_g_mean_mag
"""

KNOWN_SQL = """
SELECT TOP {n} t.source_id, gs.ra, gs.dec, gs.phot_g_mean_mag, gs.parallax,
       gs.ruwe, gs.astrometric_gof_al, gs.astrometric_excess_noise,
       t.solution_type, t.period, t.eccentricity, t.semi_major_axis,
       t.inclination, t.arg_periastron, t.pos_ascending_node, t.significance,
       t.a_thiele_innes, t.b_thiele_innes, t.f_thiele_innes, t.g_thiele_innes
FROM gaiadr4.nss_two_body_orbit AS t
JOIN gaiadr4.gaia_source AS gs ON gs.source_id = t.source_id
WHERE t.a_thiele_innes IS NOT NULL AND t.b_thiele_innes IS NOT NULL
  AND t.f_thiele_innes IS NOT NULL AND t.g_thiele_innes IS NOT NULL
  AND t.period >= 60 AND t.period <= 2000
  AND gs.phot_g_mean_mag < 11.5
  AND t.solution_type IN ('Orbital','OrbitalAlternative','AstroSpectroSB1')
ORDER BY gs.phot_g_mean_mag
"""


if __name__ == '__main__':
    if sys.argv[1] == 'quote':
        print(run(sys.argv[2], sys.argv[3], timeout=int(sys.argv[4])
                  if len(sys.argv) > 4 else 3600))
    elif sys.argv[1] == 'null':
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
        out = sys.argv[3] if len(sys.argv) > 3 else (
            f'/Users/antoine/gaia_hunt/mine/dr4_null.csv')
        run(NULL_SQL.format(n=n, g1=11, g2=14, gof=25), out)
    elif sys.argv[1] == 'known':
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
        out = sys.argv[3] if len(sys.argv) > 3 else (
            '/Users/antoine/gaia_hunt/mine/dr4_known.csv')
        run(KNOWN_SQL.format(n=n), out)
    elif sys.argv[1] == 'run':
        q = open(sys.argv[2]).read() if sys.argv[2] != '-' else sys.stdin.read()
        run(q, sys.argv[3])
