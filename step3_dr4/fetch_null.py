#!/usr/bin/env python3
"""Fetch the real-null sample, paginated by source_id range.

The combined query (join on all_source_flags + the astrometric cuts) does not
fit in the archive's sync window: TOP 50 succeeds in ~17 s but TOP 200 dies
with HTTP 408.  Sorting is not an option either (ORDER BY on that join times
out).  So page by source_id range -- source_id is ~1e18, and each 1e17-wide
band holds enough matches.

Cuts: G 11-14, astrometric_gof_al > 25 (bad single-star fit), ruwe < 1.6,
and no published NSS companion (checked afterwards, cheaply, with a small IN).
"""
import sys
import time

sys.path.insert(0, '/Users/antoine/gaia_hunt/mine')
import dr4_auth as A                                   # noqa: E402

OUT = '/Users/antoine/gaia_hunt/mine/dr4_null.csv'
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
W = 10 ** 17
LO0 = 10 ** 16
KMAX = 120

op = A.session()
print('login OK', flush=True)
hdr, rows = None, []
t0 = time.time()
k = 0
while len(rows) < TARGET and k < KMAX:
    lo = LO0 + k * W
    hi = lo + W
    k += 1
    q = ("SELECT TOP 60 gs.source_id, gs.ra, gs.dec, gs.phot_g_mean_mag,"
         " gs.parallax, gs.ruwe, gs.astrometric_gof_al,"
         " gs.astrometric_excess_noise"
         " FROM gaiadr4.gaia_source AS gs"
         f" WHERE gs.source_id BETWEEN {lo} AND {hi}"
         " AND gs.phot_g_mean_mag BETWEEN 11 AND 14"
         " AND gs.astrometric_gof_al > 25 AND gs.ruwe < 1.6")
    try:
        b, dt = A.adql(op, q, timeout=120, retries=1)
        L = b.strip().splitlines()
        if len(L) > 1:
            hdr = hdr or L[0]
            rows += L[1:]
        print(f'  band {k:3d} {lo:.3e}: {max(len(L)-1,0):3d} '
              f'(total {len(rows):5d}, {time.time()-t0:.0f}s)', flush=True)
    except Exception as exc:
        print(f'  band {k:3d}: FAIL {type(exc).__name__}', flush=True)
    if rows:
        open(OUT, 'w').write(hdr + "\n" + "\n".join(rows) + "\n")
print(f'\nDONE {len(rows)} rows in {time.time()-t0:.0f}s -> {OUT}', flush=True)
