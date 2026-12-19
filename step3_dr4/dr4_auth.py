#!/usr/bin/env python3
"""Authenticated Gaia archive TAP client (dedicated job queue).

Logs in to https://gea.esac.esa.int/tap-server/login with the credentials in
the GAIA_USER / GAIA_PASSWORD environment variables, keeps the JSESSIONID cookie, and
runs ADQL against the sync endpoint.  Anonymous queries share one congested
queue (the source of the HTTP 408s); a logged-in session gets its own.

Usage:
    dr4_auth.py null <N> <out.csv>
    dr4_auth.py known <N> <out.csv> [gmax]
    dr4_auth.py adql "<query>" <out.csv>
"""
import http.cookiejar
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = 'https://gea.esac.esa.int/tap-server'
LOGIN = BASE + '/login'
SYNC = BASE + '/tap/sync'


def creds():
    try:
        return os.environ['GAIA_USER'], os.environ['GAIA_PASSWORD']
    except KeyError:
        sys.exit('GAIA_USER et GAIA_PASSWORD absents : compte de l\'archive Gaia requis '
                 '(dr4_fetch.py, lui, fonctionne en anonyme)')


def session():
    """Log in and return an opener carrying the session cookie."""
    u, p = creds()
    cj = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    d = urllib.parse.urlencode({'username': u, 'password': p}).encode()
    r = op.open(urllib.request.Request(
        LOGIN, data=d,
        headers={'Content-Type': 'application/x-www-form-urlencoded',
                 'User-Agent': 'Mozilla/5.0'}), timeout=90)
    body = r.read().decode('utf-8', 'ignore')
    if r.status != 200 or 'OK' not in body[:20]:
        raise RuntimeError(f'login failed: HTTP {r.status} {body[:120]}')
    return op


def adql(op, q, timeout=1200, retries=3):
    u = SYNC + '?' + urllib.parse.urlencode(
        {'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'csv', 'QUERY': q})
    last = None
    for a in range(retries):
        try:
            t0 = time.time()
            b = op.open(u, timeout=timeout).read().decode('utf-8', 'ignore')
            if b.lstrip().startswith('<VOTABLE') and 'ERROR' in b[:800]:
                raise RuntimeError(b[150:400].replace('\n', ' '))
            return b, time.time() - t0
        except Exception as exc:
            last = exc
            print(f'    retry {a+1}/{retries}: {exc}', flush=True)
            time.sleep(10 * (a + 1))
    raise RuntimeError(f'query failed after {retries}: {last}')


NULL_Q = """
SELECT TOP {n} gs.source_id, gs.ra, gs.dec, gs.phot_g_mean_mag, gs.parallax,
       gs.ruwe, gs.astrometric_gof_al, gs.astrometric_excess_noise
FROM gaiadr4.gaia_source AS gs
JOIN gaiadr4.all_source_flags AS fl ON fl.source_id = gs.source_id
WHERE fl.has_epoch_astrometry = 'true' AND fl.non_single_star = 0
  AND gs.phot_g_mean_mag BETWEEN {g1} AND {g2}
  AND gs.astrometric_gof_al > 25
  AND gs.parallax_over_error > 5
  AND gs.ruwe < 1.6
"""

KNOWN_Q = """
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
  AND gs.phot_g_mean_mag < {gmax}
  AND t.solution_type IN ('Orbital','OrbitalAlternative','AstroSpectroSB1')
"""


ASYNC = BASE + '/tap/async'


def async_run(op, q, out, fmt='csv', timeout=5400, poll=10):
    """Submit to the UWS async endpoint, poll the phase, fetch the result."""
    import re
    data = urllib.parse.urlencode({'REQUEST': 'doQuery', 'LANG': 'ADQL',
                                   'FORMAT': fmt, 'QUERY': q}).encode()
    req = urllib.request.Request(ASYNC, data=data)
    r = op.open(req, timeout=120)
    job = r.geturl() or r.headers.get('Location')
    print('    job:', job, flush=True)
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        try:
            ph = op.open(job + '/phase', timeout=60).read().decode().strip()
        except Exception as exc:
            ph = f'poll-error {exc}'
        if ph != last:
            print(f'    phase={ph}  ({time.time()-t0:.0f}s)', flush=True)
            last = ph
        if ph in ('COMPLETED', 'ERROR', 'ABORTED', 'UNKNOWN'):
            break
        time.sleep(poll)
    if last != 'COMPLETED':
        try:
            e = op.open(job + '/error', timeout=60).read().decode()
            print('    ERROR:', e[:400])
        except Exception:
            pass
        return False
    b = op.open(job + '/results/result', timeout=900).read().decode('utf-8', 'ignore')
    open(out, 'w').write(b)
    print(f'    {len(b.splitlines())-1} rows -> {out}', flush=True)
    return True


if __name__ == '__main__':
    mode = sys.argv[1]
    print('logging in ...', flush=True)
    op = session()
    print('  logged in OK', flush=True)
    if mode == 'null':
        n, out = int(sys.argv[2]), sys.argv[3]
        async_run(op, NULL_Q.format(n=n, g1=11, g2=14), out)
    elif mode == 'nullsync':
        n, out = int(sys.argv[2]), sys.argv[3]
        b, dt = adql(op, NULL_Q.format(n=n, g1=11, g2=14))
        open(out, 'w').write(b)
        print(f'  NULL: {len(b.splitlines())-1} rows in {dt:.0f}s -> {out}')
    elif mode == 'known':
        n, out = int(sys.argv[2]), sys.argv[3]
        gmax = float(sys.argv[4]) if len(sys.argv) > 4 else 11.5
        b, dt = adql(op, KNOWN_Q.format(n=n, gmax=gmax))
        open(out, 'w').write(b)
        print(f'  KNOWN: {len(b.splitlines())-1} rows in {dt:.0f}s -> {out}')
    else:
        out = sys.argv[3] if len(sys.argv) > 3 else '/tmp/out.csv'
        b, dt = adql(op, sys.argv[2])
        open(out, 'w').write(b)
        print(f'  {len(b.splitlines())-1} rows in {dt:.0f}s -> {out}')
