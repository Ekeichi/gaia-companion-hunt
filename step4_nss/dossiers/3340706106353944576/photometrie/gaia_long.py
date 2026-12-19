"""(4b) Long-period variability of the giant (rotation, ellipsoidal at P_orb/2) in Gaia G epochs after removing the eclipses.
usage: gaia_long.py"""
import json, sys, numpy as np, pandas as pd
from astropy.timeseries import LombScargle
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from common import D
from ephem import model
from ltte_check import tau
HERE = __file__.rsplit('/', 1)[0]
J = json.load(open(f'{HERE}/ephem.json')); G = json.load(open(f'{HERE}/gaia_ep.json'))
tpl = [J['template'][k] for k in ['d1', 'd2', 't14a', 't23a', 't14b', 't23b', 'phase2']]
T0, P, A = 3236.02855, 1.18571400, 0.878          # LTTE-corrected ephemeris printed by gaia_ep.py
ep = pd.read_parquet(f'{D}/ep_phot.parquet')
for band in ['g', 'bp', 'rp']:
    t = ep[f'{band}_obs_time'].values - 1802.5; f = ep[f'{band}_flux'].values; e = ep[f'{band}_flux_error'].values
    ok = np.isfinite(t) & np.isfinite(f); t, f, e = t[ok], f[ok] / np.median(f[ok]), e[ok] / np.median(f[ok])
    r = f / (1 - G[band]['scale'] * (1 - model(t - A * tau(t), tpl, P, T0))) - 1
    ok = np.abs(r) < 5 * 1.4826 * np.median(np.abs(r)); t, r, e = t[ok], r[ok], e[ok]
    ls = LombScargle(t, r, e); fr, pw = ls.autopower(minimum_frequency=1 / 2000, maximum_frequency=1 / 5, samples_per_peak=20)
    i = np.argmax(pw)
    amp = lambda Pd: np.ptp(ls.model(np.linspace(0, Pd, 200), 1 / Pd)) / 2 * 1e6
    print(f'{band.upper():2s}: n={len(t)} rms={np.std(r)*1e6:.0f} ppm; best period {1/fr[i]:.1f} d (power {pw[i]:.2f}, FAP {ls.false_alarm_probability(pw[i]):.2f}); '
          f'semi-amp at P_orb/2=428.7 d: {amp(428.73):.0f} ppm, at P_orb: {amp(857.46):.0f} ppm')
