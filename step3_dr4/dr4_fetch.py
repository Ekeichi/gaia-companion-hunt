#!/usr/bin/env python3
"""Fetch the two DR4 samples and their epoch astrometry.

  known  -- published NSS orbits with Thiele-Innes (the known-answer set)
  null   -- sources with epoch astrometry, no published companion (the real null)

Epoch astrometry comes from the DataLink service (the table is NOT in TAP):
    POST https://gea.esac.esa.int/data-server/data
    ID=<comma separated source_ids>  RELEASE='Gaia DR4'
    RETRIEVAL_TYPE=EPOCH_ASTROMETRY  DATA_STRUCTURE=DATAMODEL_STANDARD
    FORMAT=votable  VALID_DATA=false  USE_ZIP_ALWAYS=true
Returns a zip of one VOTable XML per source.

Usage: dr4_fetch.py known|knownmeta|nullmeta|epochs <tag> [N]
"""
import io
import os
import subprocess
import sys
import time
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed


from paths import HERE, DR4_EPOCHS as CACHE  # noqa: E402
DL = 'https://gea.esac.esa.int/data-server/data'
TAP = 'https://gea.esac.esa.int/tap-server/tap/sync'


def adql(query, timeout=600, fmt='csv'):
    cmd = ['curl', '-sS', '-L', '-m', str(timeout), '-G', TAP,
           '--data-urlencode', 'REQUEST=doQuery',
           '--data-urlencode', 'LANG=ADQL',
           '--data-urlencode', f'FORMAT={fmt}',
           '--data-urlencode', 'QUERY=' + query]
    return subprocess.run(cmd, capture_output=True, text=True,
                          timeout=timeout + 60).stdout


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
  AND gs.phot_g_mean_mag < {gmax}
  AND t.solution_type IN ('Orbital','OrbitalAlternative','AstroSpectroSB1')
ORDER BY gs.phot_g_mean_mag
"""

NULL_SQL = """
SELECT TOP {n} gs.source_id, gs.ra, gs.dec, gs.phot_g_mean_mag,
       gs.parallax, gs.ruwe, gs.astrometric_gof_al,
       gs.astrometric_excess_noise
FROM gaiadr4.gaia_source AS gs
JOIN gaiadr4.all_source_flags AS f ON f.source_id = gs.source_id
WHERE f.has_epoch_astrometry = 'true'
  AND gs.phot_g_mean_mag BETWEEN {g1} AND {g2}
  AND gs.astrometric_gof_al > 25
  AND gs.parallax_over_error > 5
  AND gs.ruwe < 1.6
  AND gs.source_id NOT IN (SELECT na.source_id
                             FROM gaiadr4.nss_two_body_orbit AS na)
ORDER BY gs.phot_g_mean_mag
"""


def _get(part, timeout, tries):
    """One DataLink request; returns {xml name: bytes} or None."""
    params = {'ID': ','.join(str(s) for s in part),
              'RELEASE': 'Gaia DR4',
              'RETRIEVAL_TYPE': 'EPOCH_ASTROMETRY',
              'DATA_STRUCTURE': 'DATAMODEL_STANDARD',
              'FORMAT': 'votable', 'VALID_DATA': 'false',
              'USE_ZIP_ALWAYS': 'true'}
    for a in range(tries):
        r = subprocess.run(
            ['curl', '-sS', '-L', '-m', str(timeout), '-X', 'POST', DL,
             '-H', 'Content-Type: application/x-www-form-urlencoded',
             '--data', urllib.parse.urlencode(params)],
            capture_output=True, timeout=timeout + 60)
        try:                      # réponse coupée (archive lente) : on retente au lieu de planter
            with zipfile.ZipFile(io.BytesIO(r.stdout)) as zf:
                if r.returncode == 0 and zf.testzip() is None:
                    return {n: zf.read(n) for n in zf.namelist() if n.endswith('.xml')}
        except zipfile.BadZipFile:
            pass
        time.sleep(5 * (a + 1))
    return None


def fetch_epochs(ids, chunk=4, timeout=900, tries=3, workers=10):
    """Download the epoch astrometry; returns {sid: path}.

    The archive spends ~30 s per source whatever the chunk size, but serves
    concurrent requests in parallel: small chunks, several in flight."""
    os.makedirs(CACHE, exist_ok=True)
    paths, failed = {}, {}
    todo = []
    for s in ids:
        p = os.path.join(CACHE, f'EPOCH_{s}.xml')
        if os.path.isfile(p) and os.path.getsize(p) > 5000:
            paths[s] = p
        else:
            todo.append(s)
    print(f"  {len(paths)} cached, {len(todo)} to fetch", flush=True)
    parts = [todo[k:k + chunk] for k in range(0, len(todo), chunk)]
    n_done, t0 = 0, time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_get, p, timeout, tries): p for p in parts}
        for fut in as_completed(futs):
            part, members = futs[fut], fut.result()
            n_done += len(part)
            if members is None:
                print(f"  FAILED chunk {part[0]}.. ({len(part)} ids)", flush=True)
                failed.update({s: 'request failed' for s in part})
                continue
            for s in part:
                name = next((n for n in members if f'_{s}.xml' in n), None)
                if name is None:
                    failed[s] = 'no epoch astrometry in reply'
                    continue
                with open(os.path.join(CACHE, f'EPOCH_{s}.xml'), 'wb') as fh:
                    fh.write(members[name])
                paths[s] = os.path.join(CACHE, f'EPOCH_{s}.xml')
            if n_done % 200 < chunk:
                el = time.time() - t0
                print(f"  {n_done}/{len(todo)}  {n_done/el:.2f}/s  "
                      f"reste ~{(len(todo)-n_done)/(n_done/el)/3600:.1f} h  "
                      f"({len(failed)} échecs)", flush=True)
    return paths, failed


if __name__ == '__main__':
    mode = sys.argv[1]
    tag = sys.argv[2] if len(sys.argv) > 2 else 'sample'
    if mode in ('knownmeta', 'nullmeta'):
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 500
        sql = (KNOWN_SQL.format(n=n, gmax=11.0) if mode == 'knownmeta'
               else NULL_SQL.format(n=n, g1=11, g2=14))
        t0 = time.time()
        txt = adql(sql, timeout=900)
        p = f'{HERE}/dr4_{tag}.csv'
        open(p, 'w').write(txt)
        nl = len([l for l in txt.splitlines() if l.strip()]) - 1
        print(f"  {mode}: {nl} rows in {time.time()-t0:.0f}s -> {p}")
        if txt.lstrip().startswith('<VOTABLE'):
            print("  *** TAP ERROR ***")
            print(txt[:700])
        else:
            print("  first data line:", txt.splitlines()[1][:160]
                  if nl > 0 else "NONE")
    elif mode == 'epochs':
        import csv
        csvp = f'{HERE}/dr4_{tag}.csv'
        with open(csvp) as fh:
            ids = [int(r['source_id']) for r in csv.DictReader(fh)]
        print(f"  fetching epoch astrometry for {len(ids)} sources")
        t0 = time.time()
        ch = int(sys.argv[3]) if len(sys.argv) > 3 else 4
        paths, failed = fetch_epochs(ids, chunk=ch)
        print(f"  done in {time.time()-t0:.0f}s: {len(paths)} ok, "
              f"{len(failed)} failed")
        if failed:
            print("  first failures:",
                  list(failed.items())[:3])
