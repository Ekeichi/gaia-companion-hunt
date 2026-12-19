"""Individual eclipse times of the 1.1857-d EB, per pipeline.
Method (independent of the first agent's chunked-template chi2 scan):
  1. symmetric empirical template per eclipse type, built from SPOC S71+S72 (200 s), local quadratic baseline per eclipse;
  2. every single eclipse fitted with tc, depth scale and a local quadratic baseline over |t - tc| < 0.30 d;
     the template is integrated over the exposure time (30 min for S6).
Output: eclipse_times.csv (one row per eclipse and pipeline)."""
import glob
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from common import DATA, DAY, load_hlsp, cutout_phot

P0, T00 = 1.1857112, 3260.9264          # first-agent period; T0 = deeper (primary) eclipse, refined by the O-C fits
HW, WIN = 0.085, 0.30                   # eclipse half-width (d) and fit window half-width (d)
tess = f'{DATA}/tess'
PIPES = {  # sector -> {pipeline: (t, f)}
    'S6': {'QLP_KSP': lambda: load_hlsp(f'{tess}/hlsp_qlp_tess_ffi_s0006-0000000436009284_tess_v01_llc.fits', 'KSPSAP_FLUX'),
           'QLP_SAP': lambda: load_hlsp(f'{tess}/hlsp_qlp_tess_ffi_s0006-0000000436009284_tess_v01_llc.fits', 'SAP_FLUX'),
           'OWN': lambda: cutout_phot(glob.glob(f'{tess}/x6/*.fits')[0])[:2]},
    'S71': {'SPOC_PDC': lambda: load_hlsp(glob.glob(f'{tess}/hlsp_tess-spoc*s0071*.fits')[0], 'PDCSAP_FLUX'),
            'QLP_DET': lambda: load_hlsp(f'{tess}/hlsp_qlp_tess_ffi_s0071-0000000436009284_tess_v01_llc.fits', 'DET_FLUX'),
            'OWN': lambda: cutout_phot(glob.glob(f'{tess}/x71/*.fits')[0])[:2]},
    'S72': {'SPOC_PDC': lambda: load_hlsp(glob.glob(f'{tess}/hlsp_tess-spoc*s0072*.fits')[0], 'PDCSAP_FLUX'),
            'QLP_DET': lambda: load_hlsp(f'{tess}/hlsp_qlp_tess_ffi_s0072-0000000436009284_tess_v01_llc.fits', 'DET_FLUX'),
            'OWN': lambda: cutout_phot(glob.glob(f'{tess}/x72/*.fits')[0])[:2]},
    'S98': {'QLP_DET': lambda: load_hlsp(f'{tess}/qlp98.fits', 'DET_FLUX'),
            'QLP_SAP': lambda: load_hlsp(f'{tess}/qlp98.fits', 'SAP_FLUX'),
            'OWN': lambda: cutout_phot(glob.glob(f'{tess}/x98/*.fits')[0])[:2]},
    'S1751': {'SPOC_PDC': lambda: load_hlsp(glob.glob(f'{tess}/hlsp_tess-spoc*s1751*.fits')[0], 'PDCSAP_FLUX')},
}
EXPT = {'S6': 1800 / DAY}


def local_windows(t, f, tcs):
    """Yield (tc_pred, dt, f) for each predicted eclipse with enough in- and out-of-eclipse coverage."""
    for tc in tcs:
        m = np.abs(t - tc) < WIN
        dt = t[m] - tc
        if np.sum(np.abs(dt) < HW * 0.6) >= 3 and np.sum(dt < -HW) >= 3 and np.sum(dt > HW) >= 3:
            yield tc, dt, f[m]


def predicted(t, kind, P=P0, T0=T00, off=0.0):
    ph0 = 0.0 if kind == 'pri' else 0.5
    n = np.arange(np.floor((t.min() - T0) / P) - 1, np.ceil((t.max() - T0) / P) + 2)
    return n, T0 + (n + ph0) * P + off


def build_template(series, kind, off):
    """Symmetric template g(|x|) (depth-normalised to 1 at centre) from locally detrended eclipses."""
    xs, ys = [], []
    for t, f in series:
        n, tcs = predicted(t, kind, off=off)
        for tc, dt, ff in local_windows(t, f, tcs):
            o = np.abs(dt) > HW
            c = np.polyfit(dt[o], ff[o], 2)
            xs.append(dt); ys.append(ff / np.polyval(c, dt) - 1)
    x, y = np.abs(np.concatenate(xs)), np.concatenate(ys)
    b = np.linspace(0, WIN, 61); xc = 0.5 * (b[1:] + b[:-1])
    prof = np.array([np.median(y[(x >= lo) & (x < hi)]) for lo, hi in zip(b[:-1], b[1:])])
    prof[xc > HW] = 0.0
    prof = np.convolve(np.r_[prof[1::-1], prof, np.zeros(2)], np.ones(3) / 3, 'same')[2:-2]
    depth = -prof[0]
    return lambda dt: np.interp(np.abs(dt), xc, prof / depth, right=0.0), depth


def fit_one(dt, ff, tmpl, expt=None):
    """Fit ff = poly2(dt) * (1 - s * tmpl(dt - d)); returns d, err(d), s, chi2_red."""
    sub = np.linspace(-0.5, 0.5, 9) * expt if expt else np.zeros(1)
    def design(d):
        g = np.mean([tmpl(dt - d + u) for u in sub], axis=0)
        return np.vstack([np.ones_like(dt), dt, dt**2, -g]).T
    def chi(d):
        X = design(d); c, *_ = np.linalg.lstsq(X, ff, rcond=None)
        return np.sum((ff - X @ c)**2)
    r = minimize_scalar(chi, bounds=(-0.03, 0.03), method='bounded', options={'xatol': 1e-6})
    d = r.x
    X = design(d); c, *_ = np.linalg.lstsq(X, ff, rcond=None)
    s2 = r.fun / (len(ff) - 5)
    h = 2e-4
    curv = (chi(d + h) - 2 * r.fun + chi(d - h)) / h**2
    err = np.sqrt(2 * s2 / curv) if curv > 0 else np.nan
    return d, err, c[3] / c[0], s2


if __name__ == '__main__':
    from common import ltte_eb
    off = lambda t: ltte_eb(t, 0.88)             # only to align eclipses when building the template
    spoc = [PIPES[s]['SPOC_PDC']() for s in ('S71', 'S72')]
    align = np.mean(off(np.concatenate([t for t, _ in spoc])))
    tmpl = {k: build_template(spoc, k, align) for k in ('pri', 'sec')}
    print({k: round(v[1] * 1e6) for k, v in tmpl.items()}, 'ppm template depths')
    rows = []
    for sec, pipes in PIPES.items():
        for pipe, loader in pipes.items():
            t, f = loader()
            for kind in ('pri', 'sec'):
                n, tcs = predicted(t, kind)
                tcs = tcs + off(tcs)
                ncyc = dict(zip(np.round(tcs, 6), n))
                for tc, dt, ff in local_windows(t, f, tcs):
                    d, e, s, s2 = fit_one(dt, ff, tmpl[kind][0], EXPT.get(sec))
                    rows.append((sec, pipe, kind, int(ncyc[round(tc, 6)]), tc + d, e, s, np.sqrt(s2), len(dt)))
            print(sec, pipe, sum(r[1] == pipe and r[0] == sec for r in rows), 'eclipses')
    df = pd.DataFrame(rows, columns=['sector', 'pipeline', 'kind', 'n', 'tmin', 'err', 'depth', 'rms', 'npts'])
    df.to_csv('eclipse_times.csv', index=False, float_format='%.7f')
    # self-check: a synthetic eclipse shifted by +3.0 min is recovered
    rng = np.random.default_rng(1); dt = np.arange(-WIN, WIN, 200 / DAY)
    ff = (1 + 1e-4 * dt) * (1 + tmpl['pri'][1] * tmpl['pri'][0](dt - 3 / 1440)) + rng.normal(0, 4e-4, dt.size)   # template < 0
    d = fit_one(dt, ff, tmpl['pri'][0])[0]
    assert abs(d * 1440 - 3.0) < 1.5, d * 1440
    print('self-check ok: injected +3.00 min, recovered %+.2f min' % (d * 1440))
