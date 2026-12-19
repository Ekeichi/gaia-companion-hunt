"""Monte-Carlo geometry of the giant <-> inner-EB conjunctions (occultation of the EB by the giant, transit of the EB
across the giant), 2018-2032, from the joint RV+timing posterior (ltte_posterior.npy) or from Gaia priors.
Writes conjunctions.csv and prints S98 diagnostics. Optional: condition on the S98 eclipse disappearance."""
import json, sys
import numpy as np, pandas as pd
from common import G, true_anom

RSUN_AU = 215.032
R1_MU, R1_SIG = 22.3, 1.5        # giant radius (Rsun): L ~ 187-207 Lsun from the corrected/raw parallax, Teff 4520 +- 100 K
S_IN = 3.1 + 1.2                 # projected half-extent of the inner pair (orbit radius ~3.1 Rsun + stellar radius ~1.2 Rsun)
N = 12000                        # S98 conditioning keeps ~4 % of samples
rng = np.random.default_rng(42)


def samples(src):
    if src == 'joint':
        ch = np.load('ltte_posterior.npy')
        c = ch[rng.integers(0, len(ch), N)]
        A, P, Tp, K1 = c[:, 3], c[:, 4], c[:, 5], c[:, 8]
        e = c[:, 6]**2 + c[:, 7]**2; w = np.degrees(np.arctan2(c[:, 7], c[:, 6])) % 360
    else:   # Gaia solution, independent Gaussian errors, LTTE amplitude from ltte_fit (Gaia orbit fixed)
        r = json.load(open('ltte_results.json'))['baseline']['ltte']
        g = lambda k: rng.normal(G[k], G['s' + k], N)
        P, Tp, e, w, K1 = g('P'), g('Tp'), g('e'), g('w'), g('K1')
        A = rng.normal(r['p'][3], r['e'][3], N)
    inc = np.radians(rng.normal(G['i'], G['si'], N))
    fm = 1.0361e-7 * (1 - e**2)**1.5 * K1**3 * P
    M2 = fm * (1 + A)**2 / np.sin(inc)**3
    M1 = A * M2
    a = ((M1 + M2) * (P / 365.25)**2)**(1 / 3) * RSUN_AU
    R1 = rng.normal(R1_MU, R1_SIG, N)
    return dict(P=P, Tp=Tp, e=e, w=w, inc=inc, a=a, R1=R1, M1=M1, M2=M2, A=A)


def sky(s, t):
    """Projected separation (Rsun) and line-of-sight sign (z1<0: giant in front) on a time grid t[N, k]."""
    nu = true_anom(t, s['P'][:, None], s['Tp'][:, None], s['e'][:, None])
    u = np.radians(s['w'])[:, None] + nu
    r = s['a'][:, None] * (1 - s['e'][:, None]**2) / (1 + s['e'][:, None] * np.cos(nu))
    rho = r * np.sqrt(np.cos(u)**2 + (np.sin(u) * np.cos(s['inc'][:, None]))**2)
    return rho, np.sin(u)


def events(s, t_lo, t_hi):
    """One row per conjunction (kind, cycle) with median/percentile times, impact parameter, durations, probabilities."""
    rows = []
    tc_ref = {'occ': 3988.7, 'tra': 3988.7 + 302.3}   # approximate epochs (Gaia), used only to enumerate cycles
    for kind in ('occ', 'tra'):
        for k in range(-4, 6):
            t0 = tc_ref[kind] + k * G['P']
            if not (t_lo < t0 < t_hi):
                continue
            tg = t0 + np.linspace(-25, 25, 2501)[None, :] + 0 * s['P'][:, None]
            rho, sz = sky(s, tg)
            front = (sz < 0) if kind == 'occ' else (sz > 0)
            rho = np.where(front, rho, np.inf)
            j = np.argmin(rho, axis=1)
            tmin = tg[np.arange(N), j]; b = rho[np.arange(N), j]
            def window(R):
                inside = rho < R[:, None]
                has = inside.any(1)
                t_in = np.where(has, tg[np.arange(N), np.argmax(inside, 1)], np.nan)
                t_out = np.where(has, tg[np.arange(N), inside.shape[1] - 1 - np.argmax(inside[:, ::-1], 1)], np.nan)
                return t_in, t_out, has
            ci, co, hc = window(s['R1'])               # EB barycentre behind (occ) / in front of (tra) the giant's disc
            oi, oo, ho = window(s['R1'] + S_IN)         # any part of the inner pair touches the disc
            ti, to, ht = window(s['R1'] - S_IN)         # whole pair inside the disc whatever the inner orientation
            q = lambda x: np.nanpercentile(x, [16, 50, 84]) if np.isfinite(x).sum() > 20 else [np.nan] * 3
            rows.append(dict(kind=kind, cycle=k, t_conj=np.median(tmin), t_conj_sig=np.std(tmin),
                             t16=q(tmin)[0], t84=q(tmin)[2], b_med=np.median(b), b16=q(b)[0], b84=q(b)[2],
                             b_over_R1=np.median(b / s['R1']), p_centre=hc.mean(), p_any=ho.mean(), p_total=ht.mean(),
                             dur_centre=q(co - ci)[1], dur_any=q(oo - oi)[1], first_contact=q(oi)[1], last_contact=q(oo)[1],
                             first_contact16=q(oi)[0], last_contact84=q(oo)[2]))
    return pd.DataFrame(rows)


def condition_on_s98(s):
    """Importance weights from the S98 eclipse disappearance read as an occultation:
    EB barycentre already behind the limb at 3990.74 (absent eclipse) and still behind at 3994.89,
    and out again (eclipse at 80 % depth) by 3995.48 -> barycentre egress in [3994.89, 3995.48] (+-0.3 d slack for the inner orbit)."""
    tg = np.linspace(3985, 4000, 1501)[None, :] + 0 * s['P'][:, None]
    rho, sz = sky(s, tg)
    behind = (rho < s['R1'][:, None]) & (sz < 0)
    at = lambda t0: behind[:, np.argmin(np.abs(tg[0] - t0))]
    t_out = np.where(behind.any(1), tg[np.arange(N), behind.shape[1] - 1 - np.argmax(behind[:, ::-1], 1)], np.nan)
    w = at(3990.74) & at(3994.89) & np.isfinite(t_out)
    w = w * np.exp(-0.5 * (np.clip(np.abs(t_out - 3995.18) - 0.30, 0, None) / 0.3)**2)
    return np.nan_to_num(w)


def visibility(t_btjd, lat):
    """Hours per night with the target above 30 deg altitude while the Sun is below -12 deg (generic site at latitude lat)."""
    from astropy.utils import iers
    iers.conf.auto_download = False
    import astropy.units as u
    from astropy.time import Time
    from astropy.coordinates import SkyCoord, EarthLocation, AltAz, get_sun
    loc = EarthLocation(lat=lat * u.deg, lon=0 * u.deg, height=0 * u.m)
    tt = Time(t_btjd + 2457000 + np.linspace(-0.5, 0.5, 289), format='jd', scale='tdb')
    fr = AltAz(obstime=tt, location=loc)
    alt_t = SkyCoord(83.6345730 * u.deg, 11.6926618 * u.deg).transform_to(fr).alt.deg
    alt_s = get_sun(tt).transform_to(fr).alt.deg
    return 24 * np.mean((alt_t > 30) & (alt_s < -12))


def elongation(t_btjd):
    import astropy.units as u
    from astropy.time import Time
    from astropy.coordinates import SkyCoord, get_sun
    tt = Time(t_btjd + 2457000, format='jd', scale='tdb')
    return get_sun(tt).separation(SkyCoord(83.6345730 * u.deg, 11.6926618 * u.deg)).deg   # in GCRS: the Sun has no meaning in ICRS


if __name__ == '__main__':
    from astropy.time import Time
    out = []
    for src in ('joint', 'gaia'):
        s = samples(src)
        ev = events(s, 1300, 7330)
        ev.insert(0, 'source', src)
        out.append(ev)
        if src == 'joint':
            w = condition_on_s98(s)
            print(f'S98 conditioning: effective samples {w.sum()**2 / np.sum(w**2):.0f} of {N}')
            idx = rng.choice(N, N, p=w / w.sum())
            sc = {k: v[idx] for k, v in s.items()}
            evc = events(sc, 1300, 7330); evc.insert(0, 'source', 'joint+S98occ')
            out.append(evc)
            print('posterior given S98 occultation: P_out %.2f +- %.2f, T_peri %.2f +- %.2f, i %.2f +- %.2f, R1 %.1f +- %.1f, b_S98 see table'
                  % (sc['P'].mean(), sc['P'].std(), sc['Tp'].mean(), sc['Tp'].std(), np.degrees(sc['inc']).mean(), np.degrees(sc['inc']).std(),
                     sc['R1'].mean(), sc['R1'].std()))
    df = pd.concat(out, ignore_index=True)
    df['date_conj'] = Time(df.t_conj + 2457000, format='jd').iso
    df['date_conj'] = df.date_conj.str[:10]
    df['elong_sun_deg'] = [elongation(t) for t in df.t_conj]
    df['h_night_lat+30'] = [visibility(t, 30) for t in df.t_conj]
    df['h_night_lat-30'] = [visibility(t, -30) for t in df.t_conj]
    df.to_csv('conjunctions.csv', index=False, float_format='%.3f')
    pd.set_option('display.width', 250)
    cols = ['source', 'kind', 'date_conj', 't_conj', 't_conj_sig', 'b_med', 'b16', 'b84', 'p_centre', 'p_any', 'p_total', 'dur_centre', 'dur_any',
            'first_contact', 'last_contact', 'elong_sun_deg', 'h_night_lat+30', 'h_night_lat-30']
    print(df[cols].round(2).to_string())
