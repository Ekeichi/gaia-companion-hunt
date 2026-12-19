"""(2) Pixel-level localisation of the 1.186-d eclipses on TESScut cubes.
Per eclipse event: difference image = mean(out-of-eclipse, 0.12-0.30 d from mid-eclipse, both sides) - mean(in-eclipse, |dt|<0.045 d).
Averaged over events (primary and secondary separately and together). Then:
  - fractional depth map diff/oot (constant over the PSF if the signal is on the dominant star),
  - centroid of diff image vs oot image, error by bootstrap over events,
  - least-squares fit diff = A * PSF(star), PSF = empirical oot image shifted, for the target and every Gaia DR4 neighbour within 2.4'.
usage: pix.py [P T0]   writes pix_results.json, pix_maps.png"""
import json, sys, numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import shift as ndshift
from scipy.optimize import least_squares
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from common import cutout, D, RA, DEC
import pandas as pd, glob
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = __file__.rsplit('/', 1)[0]
P, T0 = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (1.185714, 3236.0278)
nb = pd.read_csv(f'{D}/nb/gaiadr4.gaia_source.csv')
nb = nb[nb.sep < 150].reset_index(drop=True)


def events(t, cube, phase0):
    """list of (oot_mean_image, diff_image) for each eclipse with enough coverage."""
    out = []
    n = np.round((t - T0 - phase0 * P) / P)
    for k in np.unique(n):
        dt = t - (T0 + (k + phase0) * P)
        i_in = np.abs(dt) < 0.045
        i_lo = (dt > -0.30) & (dt < -0.12); i_hi = (dt > 0.12) & (dt < 0.30)
        if i_in.sum() < 3 or i_lo.sum() < 3 or i_hi.sum() < 3:
            continue
        oot = 0.5 * (cube[i_lo].mean(0) + cube[i_hi].mean(0))   # symmetric: removes linear trends
        out.append((oot, oot - cube[i_in].mean(0)))
    return out


def centroid(img, box):
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    w = np.where(box, img, 0)
    return (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()


res = {}
fig, ax = plt.subplots(3, 5, figsize=(22, 13))
for col, sec in enumerate([6, 71, 72, 98, 1751]):
    t, cube, _ = cutout(sec)
    h = fits.open(glob.glob(f'{D}/tess/x{sec}/*.fits')[0])
    w = WCS(h[2].header)
    bkg = np.percentile(cube.reshape(len(t), -1), 20, axis=1)          # per-cadence scalar background
    cube = cube - bkg[:, None, None]
    ev = events(t, cube, 0.0) + events(t, cube, 0.5)
    ev1 = events(t, cube, 0.0)
    oot = np.mean([e[0] for e in ev], 0)
    diff = np.mean([e[1] for e in ev], 0)
    diffs = np.array([e[1] for e in ev])
    ediff = diffs.std(0) / np.sqrt(len(ev))
    xs, ys = w.all_world2pix(nb.ra.values, nb.dec.values, 0)
    xt, yt = xs[0], ys[0]                                                # row 0 = target (brightest)
    box = np.zeros_like(oot, bool)
    cy, cx = int(round(yt)), int(round(xt))
    box[max(cy-2, 0):cy+3, max(cx-2, 0):cx+3] = True
    c_oot = centroid(oot, box); c_dif = centroid(diff, box)
    rng = np.random.default_rng(1)
    bs = []
    for _ in range(300):
        j = rng.integers(0, len(ev), len(ev))
        bs.append(centroid(diffs[j].mean(0), box))
    bs = np.array(bs)
    off = np.hypot(c_dif[0] - c_oot[0], c_dif[1] - c_oot[1]) * 21.0
    eoff = np.hypot(*bs.std(0)) * 21.0
    # PSF test: diff = A * oot shifted from target position to candidate position (empirical PSF)
    fits_ = []
    for k in range(len(nb)):
        dx, dy = xs[k] - xt, ys[k] - yt
        if not (-1 <= xs[k] <= 11 and -1 <= ys[k] <= 11):
            continue
        model = ndshift(oot, (dy, dx), order=1, mode='constant')
        m = np.isfinite(ediff) & (ediff > 0)
        A = np.sum(model[m] * diff[m] / ediff[m]**2) / np.sum(model[m]**2 / ediff[m]**2)
        chi2 = np.sum(((diff - A * model)[m] / ediff[m])**2)
        fits_.append(dict(source_id=int(nb.source_id[k]), G=float(nb.phot_g_mean_mag[k]), sep=float(nb.sep[k]), x=float(xs[k]), y=float(ys[k]),
                          A=float(A), chi2=float(chi2)))
    fits_.sort(key=lambda d: d['chi2'])
    frac = np.where(oot > 0.05 * oot.max(), diff / oot, np.nan)
    # depth in a 3x3 core vs ring of pixels 1.5-3 px from target
    yy, xx = np.mgrid[:11, :11]; rr = np.hypot(xx - xt, yy - yt)
    core = rr < 1.2; ring = (rr > 1.5) & (rr < 3) & (oot > 0.02 * oot.max())
    fcore = diff[core].sum() / oot[core].sum(); fring = diff[ring].sum() / oot[ring].sum()
    eb = lambda s: np.sqrt((ediff[s]**2).sum()) / oot[s].sum()
    res[f'S{sec}'] = dict(n_events=len(ev), n_prim=len(ev1), target_pix=[float(xt), float(yt)], centroid_oot=c_oot, centroid_diff=c_dif,
                          offset_arcsec=float(off), offset_err_arcsec=float(eoff), depth_core=float(fcore), e_core=float(eb(core)),
                          depth_ring=float(fring), e_ring=float(eb(ring)), psf_fit_ranking=fits_[:6])
    print(f"S{sec}: {len(ev)} events; target px ({xt:.2f},{yt:.2f}); centroid oot ({c_oot[0]:.2f},{c_oot[1]:.2f}) diff ({c_dif[0]:.2f},{c_dif[1]:.2f}); "
          f"offset {off:.1f}\" ± {eoff:.1f}\"; frac depth core {fcore*1e6:.0f}±{eb(core)*1e6:.0f} ring {fring*1e6:.0f}±{eb(ring)*1e6:.0f} ppm")
    for d in fits_[:5]:
        print(f"    PSF fit {d['source_id']} G={d['G']:.2f} sep={d['sep']:5.1f}\"  A={d['A']:.4f} chi2={d['chi2']:.1f}")
    for r, (img, title) in enumerate([(oot, 'out-of-eclipse'), (diff, 'oot - in-eclipse'), (frac * 1e3, 'diff/oot [ppt]')]):
        a = ax[r, col]
        im = a.imshow(img, origin='lower', cmap='viridis', vmin=(0 if r == 2 else None), vmax=(15 if r == 2 else None))
        plt.colorbar(im, ax=a, fraction=0.046)
        a.plot(xs[1:], ys[1:], 'w+', ms=6); a.plot(xt, yt, 'rx', ms=10)
        for k in range(1, len(nb)):
            if nb.phot_g_mean_mag[k] < 16 and -0.5 < xs[k] < 10.5 and -0.5 < ys[k] < 10.5:
                a.annotate(f"{nb.phot_g_mean_mag[k]:.1f}", (xs[k], ys[k]), color='w', fontsize=7)
        if r == 1:
            a.plot(*c_dif, 'm*', ms=10); a.plot(*c_oot, 'co', mfc='none', ms=10)
        a.set_xlim(-0.5, 10.5); a.set_ylim(-0.5, 10.5); a.set_title(f'S{sec} {title}')
plt.tight_layout(); plt.savefig(f'{HERE}/pix_maps.png', dpi=75)
json.dump(res, open(f'{HERE}/pix_results.json', 'w'), indent=1, default=float)
