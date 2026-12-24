#!/usr/bin/env python3
"""Earlier reports of the catalogue systems -> prior_art.csv, one row per detection (read by stats.py).
usage: prior_art.py <dir> with these files, as downloaded on 2026-12-24:
  msc/comp.tsv (Multiple Star Catalog, 2026-06-19), mitnyan2024.tex (arXiv:2402.01486), borkovits2026.tex (arXiv:2604.04004),
  badul1.csv, badul2.csv (Zenodo 25307447, 25244484, final_set), roberts.csv, roberts_tests.csv, roberts_followup.csv (Zenodo 25456074),
  islam.csv (Zenodo 25408167, tess_triples_catalogue), taubenheim.csv (Zenodo 24817706), doos.csv (Zenodo 25327250)"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1])
# Skydex entries that call the system a triple, published before 2026-12-20 16:21 UTC (this catalogue's Zenodo time stamp)
SKYDEX = {194303667638420992: 'tic-66955501-eclipse-timing', 5311887291108314496: 'tic-355971237-eclipse-timing',
          2100093047575452032: 'bd-38-3383-eclipse-timing-triples', 5310112679343233792: 'gaia-dr4-six-hierarchical-eclipsing-triples',
          309743008344194816: 'gaia-dr4-309743008344194816 (follow-up)',
          2017581782317411968: 'tic-326639768-gaia-dr4-2017581782317411968-triple',
          2280705669439649920: 'tic-366972961-gaia-dr4-2280705669439649920-triple',
          5301373554750512768: 'tic-355797947-gaia-dr4-5301373554750512768-triple'}
# SIMBAD references (mirror of 2026-10-14) on period changes, companions or multiplicity, for systems in no list of multiple stars
SIMBAD = {6750501499009390080: '2015A&A...578A.136L', 6793440898407119872: '2015A&A...578A.136L', 3233482552748974336: '2015A&A...578A.136L',
          2987260324006310144: '2015A&A...578A.136L', 5568466129088745344: '2011MNRAS.416.2020K', 442402835747230720: '2025AJ....169...60H',
          3209640334593600896: '2019AJ....157..196K', 6725119410559325952: '2019A&A...623A..72K', 3028008572833542144: '2019A&A...623A..72K'}

p = pd.read_csv(HERE / 'triples_catalog.csv')
sid, tic = p.gaia_dr4_source_id, p.tic.astype(str)
gaia = lambda f, col='source_id': sid.isin(pd.read_csv(D / f)[col])  # noqa: E731
intex = lambda f: tic.isin(set(re.findall(r'(?<!\d)\d{6,10}(?!\d)', (D / f).read_text(errors='replace'))))  # noqa: E731

pos = np.array([(float(x[11:21]), float(x[22:32])) for x in (D / 'msc/comp.tsv').read_text(errors='replace').splitlines() if x[11:21].strip()])
near = lambda ra, de: (3600 * np.hypot((pos[:, 0] - ra) * np.cos(np.radians(de)), pos[:, 1] - de) < 5).any()  # noqa: E731

o = pd.DataFrame({'gaia_dr4_source_id': sid, 'tic': p.tic})
o['MSC2026'] = [near(a, b) for a, b in zip(p.ra, p.dec)]
o['Mitnyan24'], o['Borkovits26'] = intex('mitnyan2024.tex'), intex('borkovits2026.tex')
o['Badul26'] = gaia('badul1.csv') | gaia('badul2.csv')
o['Roberts26'], o['Islam26'] = gaia('roberts.csv'), gaia('islam.csv')
o['Taubenheim26'], o['Doos26'] = gaia('taubenheim.csv', 'gaia_dr4_source_id'), gaia('doos.csv')
o['Skydex'], o['SIMBAD_hint'] = sid.map(SKYDEX), sid.map(SIMBAD)
o['Roberts26_followup'] = gaia('roberts_followup.csv', 'gaia_dr4_source_id')      # released after version 1: not an earlier report
t = pd.read_csv(D / 'roberts_tests.csv').set_index('source_id').A.reindex(sid).values      # seconds, same Gaia orbit
o['Roberts26_A_ratio'] = (t / (p.A * p.predicted_ltte_min * 60)).round(3)
o.to_csv(HERE / 'prior_art.csv', index=False)
ab = o[p.grade.isin(['A', 'B'])]
print(ab.drop(columns=['gaia_dr4_source_id', 'tic', 'Roberts26_A_ratio']).apply(lambda s: s.notna().sum() if s.dtype == object else s.sum()).to_dict())
