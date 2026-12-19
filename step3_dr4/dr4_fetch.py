#!/usr/bin/env python3
"""Gaia DR4 data download: TAP queries and epoch astrometry.

Epochs come first from the ESA CDN Parquet golden sample (all sources with G < 16, read through
HTTP ranges), otherwise from the DataLink service (the table is not in TAP):
    POST https://gea.esac.esa.int/data-server/data
    ID=<source_ids>  RELEASE='Gaia DR4'  RETRIEVAL_TYPE=EPOCH_ASTROMETRY  FORMAT=votable
which returns a zip with one VOTable per source.

Usage: dr4_fetch.py [N]   validation sample (published NSS orbits, G < 11) -> dr4_known.csv
                          and its epochs (for validate.py)
"""
import io
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from paths import HERE, DR4_EPOCHS as CACHE  # noqa: E402
DL = 'https://gea.esac.esa.int/data-server/data'
TAP = 'https://gea.esac.esa.int/tap-server/tap/sync'
# Golden sample: all epochs of the G < 16 sources, as Parquet on the CDN.
GOLDEN = 'https://cdn.gea.esac.esa.int/Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample'


def cached(s):
    """Epochs of s already cached: CDN Parquet slice or DataLink VOTable."""
    return (os.path.isfile(os.path.join(CACHE, f'EPOCH_{s}.parquet'))
            or os.path.isfile(p := os.path.join(CACHE, f'EPOCH_{s}.xml')) and os.path.getsize(p) > 5000)


class _Range(io.RawIOBase):
    """Remote file read through HTTP Range requests: only the needed row groups are downloaded."""
    def __init__(self, url, size):
        self.url, self.pos, self.size = url, 0, size

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = (off, self.pos + off, self.size + off)[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        rng = f'bytes={self.pos}-{min(self.pos + len(b), self.size) - 1}'
        for a in range(4):
            try:
                d = urllib.request.urlopen(urllib.request.Request(self.url, headers={'Range': rng}),
                                           timeout=300).read()
                break
            except OSError:
                if a == 3:
                    raise
                time.sleep(10 * (a + 1))
        b[:len(d)] = d
        self.pos += len(d)
        return len(d)


def _golden_files():
    """{region: [(path, size)]}, from the CDN index (cached)."""
    p = os.path.join(CACHE, 'golden_files.txt')
    if not os.path.isfile(p):
        urllib.request.urlretrieve(f'{GOLDEN}/_data_file_sizes.txt', p + '.tmp')
        os.replace(p + '.tmp', p)
    files = {}
    for line in open(p):
        path, size = line.split()
        files.setdefault(path.split('/')[2].removeprefix('region='), []).append((path[2:], int(size)))
    return files


def _region(pix6, files):
    """A region is a nested HEALPix pixel: hex digit of the base pixel (0-B), then one
    base-4 digit per level. Take the deepest region that contains pix6."""
    s = '%X' % (pix6 >> 12) + ''.join(str((pix6 >> 2 * (5 - k)) & 3) for k in range(6))
    return next((s[:k] for k in range(len(s), 0, -1) if s[:k] in files), None)


def _golden_file(path, size, sids):
    """Write EPOCH_<sid>.parquet for the sids present in this file; return those written."""
    f = pq.ParquetFile(io.BufferedReader(_Range(f'{GOLDEN}/{path}', size), 1 << 16))
    m, i = f.metadata, f.schema_arrow.get_field_index('source_id')
    got = set()
    for g in range(m.num_row_groups):        # sorted by source_id: min/max statistics per row group
        st = m.row_group(g).column(i).statistics
        mine = [s for s in sids if st.min <= s <= st.max]
        if not mine:
            continue
        t = f.read_row_group(g)
        t = t.filter(pc.is_in(t['source_id'], pa.array(mine, pa.int64())))
        for s in set(t['source_id'].to_pylist()):
            out = os.path.join(CACHE, f'EPOCH_{s}.parquet')
            pq.write_table(t.filter(pc.equal(t['source_id'], s)), out + '.tmp')   # archive order, as with DataLink
            os.replace(out + '.tmp', out)
            got.add(s)
    return got


def fetch_golden(ids, workers=8):
    """Epochs from the CDN golden sample (~100 MB/s); return the sids obtained."""
    files = _golden_files()
    jobs = {}
    for s in ids:                             # source_id >> 47 = level-6 HEALPix pixel
        for pf in files.get(_region(s >> 47, files), []):
            jobs.setdefault(pf, []).append(s)
    got, t0 = set(), time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_golden_file, *pf, sids): pf for pf, sids in jobs.items()}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                got |= fut.result()
            except Exception as e:            # unreadable file: its sources will go through DataLink
                print(f'  CDN {futs[fut][0]}: {e!r}', flush=True)
            if k % 20 == 0 or k == len(futs):
                print(f'  CDN {k}/{len(futs)} files, {len(got)} sources, {time.time()-t0:.0f}s', flush=True)
    return got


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
        try:                      # truncated reply (slow archive): retry instead of crashing
            with zipfile.ZipFile(io.BytesIO(r.stdout)) as zf:
                if r.returncode == 0 and zf.testzip() is None:
                    return {n: zf.read(n) for n in zf.namelist() if n.endswith('.xml')}
        except zipfile.BadZipFile:
            pass
        time.sleep(5 * (a + 1))
    return None


def fetch_epochs(ids, chunk=4, timeout=900, tries=3, workers=10):
    """Download the epoch astrometry; returns {sid: path}.

    The CDN golden sample first; DataLink for what it lacks. DataLink spends
    ~30 s per source whatever the chunk size: small chunks, several in flight."""
    os.makedirs(CACHE, exist_ok=True)
    failed = {}
    todo = [s for s in ids if not cached(s)]
    print(f"  {len(ids) - len(todo)} cached, {len(todo)} to fetch", flush=True)
    if todo:
        got = fetch_golden(todo)
        todo = [s for s in todo if s not in got]
        print(f"  CDN: {len(got)} sources; {len(todo)} via DataLink", flush=True)
    if todo and os.environ.get('DATALINK') == '0':   # slow archive and billed VM: skip it
        print(f"  DATALINK=0: {len(todo)} sources missing from the CDN, skipped", flush=True)
        failed.update({s: 'missing from the CDN, DataLink disabled' for s in todo})
        todo = []
    paths = {s: CACHE for s in ids if cached(s)}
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
                      f"remaining ~{(len(todo)-n_done)/(n_done/el)/3600:.1f} h  "
                      f"({len(failed)} failures)", flush=True)
    return paths, failed


if __name__ == '__main__':
    import csv
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    out = f'{HERE}/dr4_known.csv'
    open(out, 'w').write(adql(KNOWN_SQL.format(n=n, gmax=11.0), timeout=900))
    ids = [int(r['source_id']) for r in csv.DictReader(open(out))]
    paths, failed = fetch_epochs(ids)
    print(f'{len(ids)} published orbits -> {out}; epochs: {len(paths)} ok, {len(failed)} failures')
