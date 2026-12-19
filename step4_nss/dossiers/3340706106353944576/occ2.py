"""Depth of each individual eclipse of the 1.186-d EB near the start of S98 (local linear baseline)."""
import numpy as np
exec(open('ltte.py').read().split('# refine P with sector shifts')[0])
P, T0, A = 1.1857112, 3259.9956, 0.88
from astropy.io import fits
tmpl = template(allt, allf, P, T0)
ph = np.linspace(0, 1, 4000); prof = tmpl(ph)
ph1 = ph[np.argmin(prof)]; d1 = prof.min()
other = np.abs(((ph - ph1 + 0.5) % 1) - 0.5) > 0.2
ph2 = ph[other][np.argmin(prof[other])]; d2 = prof[other].min()
print(f'template: primary at phase {ph1:.3f} depth {d1*1e6:.0f} ppm; secondary at {ph2:.3f} depth {d2*1e6:.0f} ppm')
d = fits.open('tess/qlp98.fits')[1].data
for col in ('SAP_FLUX', 'DET_FLUX'):
    t, f, q = d['TIME'], d[col], d['QUALITY']
    m = np.isfinite(t) & np.isfinite(f) & ((q == 0) | ((q & 2048) > 0)) & (t > 3990.5)
    t, f, q = t[m], f[m] / np.nanmedian(f[m]) - 1, q[m]
    print(f'\n{col}: per-eclipse depth (ppm), local line fit on |dt| in [0.12,0.35] d, depth = baseline - mean(|dt|<0.03 d)')
    for n in range(int((3990 - T0) / P) - 1, int((4012 - T0) / P) + 1):
        for phc, dn, lab in ((ph1, d1, 'pri'), (ph2, d2, 'sec')):
            tc = T0 + (n + phc) * P
            tc = tc + A * (-z1_over_c(np.array([tc])))[0]   # LTTE shift
            dt = t - tc
            base = (np.abs(dt) > 0.12) & (np.abs(dt) < 0.35)
            core = np.abs(dt) < 0.03
            if base.sum() < 40 or core.sum() < 8:
                continue
            c = np.polyfit(dt[base], f[base], 1)
            depth = np.polyval(c, 0) - f[core].mean()
            err = np.std(f[base] - np.polyval(c, dt[base])) / np.sqrt(core.sum())
            print(f'   {lab} BTJD {tc:8.3f}: depth {depth*1e6:+6.0f} +- {err*1e6:4.0f}  (expected {-dn*1e6:.0f}; flagged {np.mean((q[np.abs(dt)<0.35] & 2048) > 0):.2f})')
