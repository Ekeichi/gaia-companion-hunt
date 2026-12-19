#!/usr/bin/env python3
"""Piste A (exploratoire, hors pré-enregistrement) : compagnons sombres massifs dans
les orbites publiées par Gaia DR4 (nss_two_body_orbit + nss_masses de l'ESA).

  shortlist.py        -> télécharge les deux tables du CDN (~2,6 Go) si besoin,
                         écrit data/nss/compact_lowmass.csv et bh_like.csv

Coupures : orbites astrométriques (Orbital, AstroSpectroSB1) qui passent la validation
NSS DR3 (Halbwachs et al. 2023), 40 j < P < 1600 j (bien couverte par ~2000 j de
données), e < 0,9, primaire m1 <= 1,5 M☉, m2_lower > 1,4 M☉ et m2 > m1 (si le
compagnon était une étoile normale, il dominerait la lumière).
Contrôle positif : Gaia BH1 et BH2 doivent sortir.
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
LIST = 'https://gaia-dr4.eu-1.cdn77-storage.com/'   # listing S3 du CDN de l'ESA
CDN = 'https://cdn.gea.esac.esa.int/'
BH1, BH2 = 4373465352415301632, 5870569352746779008


def download(table):
    """Tous les Parquet d'une table Non-single_stars du CDN (listing paginé)."""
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
    print(f'{table}: {len(keys)} fichiers')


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
    q = o.merge(m, on='source_id')          # les solution_id des deux tables ne correspondent pas
    c = q[(q.m1 <= 1.5) & (q.m2_lower > 1.4) & (q.m2 > q.m1)].sort_values('m2_lower', ascending=False)
    c = c.drop_duplicates('source_id')
    c.to_csv(OUT / 'compact_lowmass.csv', index=False)
    c[c.m2_lower > 3].to_csv(OUT / 'bh_like.csv', index=False)
    assert {BH1, BH2} <= set(c.source_id), 'contrôle positif raté : BH1/BH2 absents'
    print(f'{len(c)} compagnons compacts possibles (m2_lower > 1,4 M☉), dont {(c.m2_lower > 3).sum()} > 3 M☉ ; '
          'BH1 et BH2 retrouvés')
