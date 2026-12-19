#!/usr/bin/env python3
"""After the hunt: vet.py on every unflagged candidate, summary table, cross-match with the
orbits already published in Gaia DR3 and DR4.

  summary.py [W]   -> hunt/vet/<source_id>.json, hunt/vet_summary.csv, hunt/published_orbits.csv

A candidate is "solid" if it has a single peak, passes the NSS a0/σ cut and gives the same a0 on
both halves of the data (within 3σ).
"""
import io
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import dr4_fetch as F
from paths import HERE

H = HERE / 'hunt'
W = int(sys.argv[1]) if len(sys.argv) > 1 else 4
c = pd.read_csv(H / 'candidates.csv').set_index('source_id')
clean = c.index[c['flags'].isna()]
(H / 'vet').mkdir(exist_ok=True)


def vet(sid):
    out = H / 'vet' / f'{sid}.json'
    if not out.exists():
        txt = subprocess.run([sys.executable, HERE / 'vet.py', str(sid)], capture_output=True, text=True, check=True).stdout
        out.write_text(txt[txt.index('{'):])        # vet.py may first print an archive banner
    return json.loads(out.read_text())


with ThreadPoolExecutor(W) as ex:
    vets = list(ex.map(vet, clean))

t = pd.DataFrame([dict(source_id=v['source_id'], F=c.loc[v['source_id'], 'F'], P_d=v['P_d'], e=v['e'],
                       a0=v['errors']['a0'], a0_over_sigma=v['errors']['a0_over_sigma'],
                       nss_cut=v['errors']['passes_nss_a0_cut'], unique_peak=v['profile']['unique_peak'],
                       halves_sigma=abs(v['halves'][0]['a0'] - v['halves'][1]['a0']) / (2 * v['errors']['sigma_a0']),
                       parallax=c.loc[v['source_id'], 'parallax'], G=c.loc[v['source_id'], 'G'],
                       M2_if_M1_1Msun=c.loc[v['source_id'], 'M2_if_M1_1Msun']) for v in vets])
t['solid'] = t.unique_peak & t.nss_cut & (t.halves_sigma < 3)
t.sort_values('F', ascending=False).round(4).to_csv(H / 'vet_summary.csv', index=False)

ids = ','.join(map(str, t.source_id[t.solid]))
pub = []
for release, col in (('dr3', 'nss_solution_type'), ('dr4', 'solution_type')):
    txt = F.adql(f'SELECT source_id, {col} AS solution_type, period FROM gaia{release}.nss_two_body_orbit '
                 f'WHERE source_id IN ({ids})')
    pub.append(pd.read_csv(io.StringIO(txt)).assign(release=release.upper()))
pub = pd.concat([p for p in pub if len(p)] or pub)   # skip empty releases
pub['P_ours_d'] = t.set_index('source_id').loc[pub.source_id, 'P_d'].values
pub['ratio'] = (pub.P_ours_d / pub.period).round(3)
pub.to_csv(H / 'published_orbits.csv', index=False)

same = pub[pub.ratio.between(0.9, 1.1)]
print(f'{len(clean)} unflagged, {t.solid.sum()} solid; already published: '
      + ', '.join(f'{r} {n} ({same[same.release == r].source_id.nunique()} at the same period)'
                  for r, n in pub.groupby('release').source_id.nunique().items())
      + f'; never published: {t.solid.sum() - pub.source_id.nunique()}')
