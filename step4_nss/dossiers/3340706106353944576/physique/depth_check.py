"""Eclipse-amplitude scale of each sector/pipeline relative to the global TESS model (dilution consistency check)."""
import numpy as np
import lc, ebfit
p = [0.7877, 0.2677, 0.2151, 70.83, 0.6607, 0.0501, 0.0023, -0.0003]
for lab, secs in (('SPOC PDCSAP', lc.load(('S71', 'S72', 'S1751'))), ('QLP SAP', lc.load(('S71', 'S72', 'S98'), qlp=True)), ('QLP S6 (30 min)', lc.load(('S6',)))):
    for k, (t, f) in secs.items():
        tc = t + lc.A_LTTE * lc.z1c(t); ph = np.mod(tc - lc.T0, lc.P) / lc.P
        X = np.vstack([np.ones(len(f)), ebfit.model(ph, *p)]).T
        c, *_ = np.linalg.lstsq(X, f, rcond=None); r = f - X @ c
        err = np.std(r) * np.sqrt(np.linalg.inv(X.T @ X)[1, 1])
        print(f'{lab:16s} {k:6s}: scale = {c[1]:.3f} +- {err:.3f}')
