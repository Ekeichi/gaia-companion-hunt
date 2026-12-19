#!/usr/bin/env python3
"""Track A (exploratory, outside the pre-registration): massive dark companions in
the orbits published in Gaia DR4 (ESA's nss_two_body_orbit + nss_masses).

  shortlist.py        -> downloads both tables from the CDN (~2.6 GB) if needed,
                         writes data/nss/compact_lowmass.csv and bh_like.csv

Cuts: astrometric orbits (Orbital, AstroSpectroSB1) that pass the NSS DR3
validation (Halbwachs et al. 2023), 40 d < P < 1600 d (well covered by ~2000 d of
data), e < 0.9, primary m1 <= 1.5 M☉, m2_lower > 1.4 M☉ and m2 > m1 (if the
companion were a normal star, it would dominate the light).
Positive control: Gaia BH1 and BH2 must come out.
"""
import os
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.dataset as ds

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'step3_dr4'))
from paths import BASE  # noqa: E402

OUT = BASE / 'data' / 'nss'
LIST = 'https://gaia-dr4.eu-1.cdn77-storage.com/'   # S3 listing of ESA's CDN
CDN = 'https://cdn.gea.esac.esa.int/'
BH1, BH2 = 4373465352415301632, 5870569352746779008


def download(table):
    """All Parquet files of a Non-single_stars table on the CDN (paginated listing)."""
    pre, keys, marker = f'Gaia/gdr4/Non-single_stars/{table}/', [], ''
    while True:
        x = urllib.request.urlopen(LIST + '?' + urllib.parse.urlencode({'prefix': pre, 'marker': marker}),
                                   timeout=60).read().decode()
        page = re.findall(r'<Key>([^<]+)</Key>', x)
        keys += [k for k in page if k.endswith('.parquet')]
        if '<IsTruncated>true' not in x or not page:
            break
        marker = page[-1]

    def get(k):
        o = OUT / table / k.removeprefix(pre)
        if not o.exists():
            o.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(CDN + k, f'{o}.tmp')
            os.replace(f'{o}.tmp', o)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(get, keys))
    print(f'{table}: {len(keys)} files')


def load(table, cols):
    return ds.dataset(OUT / table, format='parquet', partitioning='hive').to_table(columns=cols).to_pandas()


if __name__ == '__main__':
    for t in ('NssTwoBodyOrbit', 'NssMasses'):
        download(t)
    o = load('NssTwoBodyOrbit', ['source_id', 'solution_type', 'significance', 'parallax', 'parallax_error',
                                 'period', 'eccentricity', 'eccentricity_error'])
    m = load('NssMasses', ['source_id', 'm1', 'm2', 'm2_lower', 'm2_upper', 'fluxratio', 'fluxratio_lower',
                           'fluxratio_upper', 'combination_method', 'flag'])
    o = o[o.solution_type.isin(['Orbital', 'AstroSpectroSB1'])]
    P = o.period
    o = o[(o.significance > 158 / np.sqrt(P)) & (o.parallax / o.parallax_error > 20000 / P)
          & (o.eccentricity_error < 0.079 * np.log(P) - 0.244) & (P > 40) & (P < 1600) & (o.eccentricity < 0.9)]
    q = o.merge(m, on='source_id')          # the solution_id values of the two tables do not match
    c = q[(q.m1 <= 1.5) & (q.m2_lower > 1.4) & (q.m2 > q.m1)].sort_values('m2_lower', ascending=False)
    c = c.drop_duplicates('source_id')
    c.to_csv(OUT / 'compact_lowmass.csv', index=False)
    c[c.m2_lower > 3].to_csv(OUT / 'bh_like.csv', index=False)
    assert {BH1, BH2} <= set(c.source_id), 'positive control failed: BH1/BH2 missing'
    print(f'{len(c)} possible compact companions (m2_lower > 1.4 M☉), of which {(c.m2_lower > 3).sum()} > 3 M☉; '
          'BH1 and BH2 recovered')
