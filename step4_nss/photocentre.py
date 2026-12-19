#!/usr/bin/env python3
"""Piste A v2 (exploratoire) : le test du photocentre.

Quand une source a une orbite astrométrique (taille a0 du mouvement du photocentre, en mas)
et une orbite spectroscopique (demi-amplitude K1 de l'étoile visible), on compare :
    alpha = a0 / parallaxe          taille de l'orbite du photocentre (UA)
    a1    = K1 P sqrt(1-e²) / (2π sin i)   taille de l'orbite de l'étoile visible (UA)
rho = alpha / a1 = 1 - beta / B (beta : part de lumière du compagnon, B : sa part de masse).
Compagnon sombre : rho = 1. Compagnon lumineux : rho < 1. Pas besoin de la masse de l'étoile.
Contrôles positifs : Gaia BH2 (Orbital + SB1) et BH3 (AstroSpectroSB1) doivent donner rho ≈ 1.

Étape 2, le test de l'étoile cachée : pour les compagnons sombres de fonction de masse f > 0,6 M☉,
M1 = masse FLAME de Gaia (archive TAP), M2 depuis f, puis rho attendu si le compagnon était une PAIRE
d'étoiles de séquence principale de M2/2 (le cas le plus discret). tension = (rho - rho_paire) / σ_rho,
v3 (leçons des agents) : parallaxe corrigée de tentative_parallax_bias (gaia_source DR4) ; M1 = masse
FLAME seulement si sa luminosité colle à 30 % près avec celle de la parallaxe, sinon m1 de nss_masses
(isochrone calée sur la luminosité) ; f > 0,3 M☉ ; tension aussi sous M1 x 0,7, relation +0,5 mag et
parallaxe +0,02 mas (les trois sens prudents), puis les trois cumulées.

  photocentre.py   -> data/nss/photocentre.csv, dark.csv, dark_tested.csv ; affiche les survivants
"""
import io
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'step3_dr4'))
from paths import BASE  # noqa: E402

NSS = BASE / 'data' / 'nss'
AU_KM, DAY_S = 1.495978707e8, 86400.0
CONTROLS = {'BH2': 5870569352746779008, 'BH3': 4318465066420528000}
COLS = ['source_id', 'solution_type', 'significance', 'parallax', 'parallax_error', 'period', 'period_error',
        'eccentricity', 'eccentricity_error', 'semi_major_axis', 'semi_major_axis_error',
        'inclination', 'inclination_error', 'semi_amplitude_primary', 'semi_amplitude_primary_error']


def pairs():
    """Une ligne par source : solution astrométrique + K1 (de la même solution, ou d'une SB1 à même période)."""
    o = ds.dataset(NSS / 'NssTwoBodyOrbit', format='parquet', partitioning='hive').to_table(
        columns=COLS, filter=ds.field('solution_type').isin(['Orbital', 'AstroSpectroSB1', 'SB1'])).to_pandas()
    ast = o[o.solution_type != 'SB1']
    P = ast.period                                  # validation NSS DR3 (Halbwachs et al. 2023)
    ast = ast[(ast.significance > 158 / np.sqrt(P)) & (ast.parallax / ast.parallax_error > 20000 / P)
              & (ast.eccentricity_error < 0.079 * np.log(P) - 0.244)]
    joint = ast[ast.solution_type == 'AstroSpectroSB1'].copy()
    sb1 = o[o.solution_type == 'SB1'][['source_id', 'period', 'period_error', 'semi_amplitude_primary',
                                       'semi_amplitude_primary_error']]
    m = ast[ast.solution_type == 'Orbital'].drop(columns=['semi_amplitude_primary', 'semi_amplitude_primary_error'])
    m = m.merge(sb1, on='source_id', suffixes=('', '_sb1'))
    dP = np.abs(m.period - m.period_sb1) / np.hypot(m.period_error, m.period_error_sb1)
    m = m[(dP < 3) | (np.abs(m.period / m.period_sb1 - 1) < 0.02)]   # même orbite vue deux fois
    m['solution_type'] = 'Orbital+SB1'
    return pd.concat([joint, m.drop(columns=['period_sb1', 'period_error_sb1'])], ignore_index=True)


# séquence principale, masse (M☉) -> M_G, d'après Pecaut & Mamajek 2013 (G ≈ V ; ±0,5 mag)
MS_M = np.array([0.5, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10, 15, 20])
MS_G = np.array([8.9, 7.0, 6.1, 4.7, 3.9, 2.7, 1.4, 0.6, 0.0, -0.8, -1.2, -1.8, -2.6, -3.4, -3.9])
TAP = 'https://gea.esac.esa.int/tap-server/tap/sync'


def rho(q):
    i = np.radians(q.inclination)
    a1 = (q.semi_amplitude_primary * q.period * DAY_S * np.sqrt(1 - q.eccentricity ** 2)
          / (2 * np.pi * np.abs(np.sin(i)) * AU_KM))
    alpha = q.semi_major_axis / q.parallax
    r = alpha / a1
    rel = np.sqrt((q.semi_major_axis_error / q.semi_major_axis) ** 2 + (q.parallax_error / q.parallax) ** 2
                  + (q.semi_amplitude_primary_error / q.semi_amplitude_primary) ** 2
                  + (np.radians(q.inclination_error) / np.tan(i)) ** 2)
    return q.assign(a1_au=a1, alpha_au=alpha, rho=r, rho_err=r * rel)


def astro_params(ids):
    """Photométrie et paramètres FLAME / GSP de l'archive Gaia (mis en cache)."""
    cache = NSS / 'ap_cache_v3.csv'
    have = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=['source_id'])
    todo = sorted(set(ids) - set(have.source_id))
    for k in range(0, len(todo), 300):
        q = ('SELECT g.source_id, g.phot_g_mean_mag, g.bp_rp, g.ruwe, g.tentative_parallax_bias, x.logg_gspphot, '
             'x.teff_gspphot, x.ag_gspphot, x.mass_flame, x.lum_flame, r.logg_gspspec, r.teff_gspspec, '
             'r.mass_flame_spec, r.lum_flame_spec FROM gaiadr4.gaia_source AS g '
             'LEFT OUTER JOIN gaiadr4.ap_xp AS x ON x.source_id = g.source_id '
             'LEFT OUTER JOIN gaiadr4.ap_rvs AS r ON r.source_id = g.source_id '
             f'WHERE g.source_id IN ({",".join(map(str, todo[k:k + 300]))})')
        for _ in range(3):                    # l'archive est lente : on réessaie
            out = subprocess.run(['curl', '-sS', '-m', '300', '-G', TAP, '--data-urlencode', 'REQUEST=doQuery',
                                  '--data-urlencode', 'LANG=ADQL', '--data-urlencode', 'FORMAT=csv',
                                  '--data-urlencode', 'QUERY=' + q], capture_output=True, text=True).stdout
            if out.startswith('source_id'):
                break
        else:
            sys.exit('archive Gaia injoignable')
        have = pd.concat([have, pd.read_csv(io.StringIO(out))], ignore_index=True)
        have.to_csv(cache, index=False)
    return have[have.source_id.isin(ids)]


def m2_from_f(f, m1):
    """M2 tel que M2³/(M1+M2)² = f (bissection géométrique)."""
    lo, hi = np.full_like(f, 1e-3), np.full_like(f, 1e3)
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        up = mid ** 3 / (m1 + mid) ** 2 < f
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return mid


def bc_g(teff):
    """Correction bolométrique en G (Andrae et al. 2018), 3300-8000 K."""
    x = np.clip(teff, 3300, 8000) - 5772
    hot = [6.000e-02, 6.731e-05, -6.647e-08, 2.859e-11, -7.197e-15]
    cool = [1.749, 1.977e-03, 3.737e-07, -8.966e-11, -4.183e-14]
    return np.where(teff >= 4000, sum(a * x ** k for k, a in enumerate(hot)), sum(a * x ** k for k, a in enumerate(cool)))


def choose_m1(c):
    """Masse FLAME si sa luminosité colle à 30 % avec celle de la parallaxe, sinon m1 de nss_masses."""
    teff = c.teff_gspspec.fillna(c.teff_gspphot)
    mg0 = c.phot_g_mean_mag + 5 * np.log10(c.plx_c) - 10 - c.ag_gspphot.fillna(0)
    lum = 10 ** (-0.4 * (mg0 + bc_g(teff) - 4.74))
    ok_spec = np.abs(np.log10(c.lum_flame_spec / lum)) < np.log10(1.3)
    ok_xp = np.abs(np.log10(c.lum_flame / lum)) < np.log10(1.3)
    m1 = np.where(ok_spec, c.mass_flame_spec, np.where(ok_xp, c.mass_flame, c.m1_nss))
    src = np.where(ok_spec, 'FLAME-RVS', np.where(ok_xp, 'FLAME-XP', 'nss_masses'))
    return c.assign(L_plx=lum, M1=m1, M1_src=src)


def tension(c, k_m1=1.0, dplx=0.0, dmag=0.0):
    """Écart (σ) entre rho mesuré et rho attendu si le compagnon était une paire d'étoiles de M2/2."""
    m1 = c.M1 * k_m1
    m2 = m2_from_f(c.f.to_numpy(), m1.to_numpy())
    plx = c.plx_c + dplx
    mg0 = c.phot_g_mean_mag + 5 * np.log10(plx) - 10 - c.ag_gspphot.fillna(0)
    mg_pair = np.interp(np.log10(m2 / 2), np.log10(MS_M), MS_G) - 2.5 * np.log10(2) + dmag
    beta = 1 / (1 + 10 ** (-0.4 * (mg0 - mg_pair)))
    return (c.rho * c.parallax / plx - (1 - beta * (m1 + m2) / m2)) / c.rho_err   # rho recalculé à cette parallaxe


if __name__ == '__main__':
    q = rho(pairs())
    q = q[np.isfinite(q.rho) & (q.rho_err > 0)]
    q.to_csv(NSS / 'photocentre.csv', index=False)
    for name, s in CONTROLS.items():
        r = q[q.source_id == s]
        assert len(r), f'contrôle {name} absent'
        print(f'contrôle {name}: rho = {r.rho.iloc[0]:.3f} ± {r.rho_err.iloc[0]:.3f} ({r.solution_type.iloc[0]})')
    good = q[(q.rho_err < 0.1) & (q.parallax / q.parallax_error > 10)
             & (q.period > 40) & (q.period < 1600) & (q.eccentricity < 0.9)]   # orbite bien couverte
    dark = good[good.rho > 1 - 2 * good.rho_err]
    dark.sort_values('rho_err').to_csv(NSS / 'dark.csv', index=False)
    print(f'{len(q)} paires astrométrie + vitesses radiales ; {len(good)} précises (σ_rho < 0,1, plx/σ > 10) ; '
          f'{len(dark)} compatibles avec un compagnon sombre (rho > 1 - 2σ)')
    print('rho, percentiles 5/25/50/75/95 :', np.percentile(good.rho, [5, 25, 50, 75, 95]).round(3))

    d = dark.assign(f=dark.a1_au ** 3 / (dark.period / 365.25) ** 2)
    a1_rel = np.sqrt((d.semi_amplitude_primary_error / d.semi_amplitude_primary) ** 2
                     + (np.radians(d.inclination_error) / np.tan(np.radians(d.inclination))) ** 2
                     + (d.eccentricity * d.eccentricity_error / (1 - d.eccentricity ** 2)) ** 2)
    d = d.assign(f_err=d.f * np.sqrt((3 * a1_rel) ** 2 + (2 * d.period_error / d.period) ** 2))
    d = d[d.f - 2 * d.f_err > 0.3]           # sélection brute = sur-ensemble : la correction de parallaxe baisse rho
    d = d.merge(astro_params(list(d.source_id)), on='source_id', how='left')
    m1_nss = ds.dataset(NSS / 'NssMasses', format='parquet', partitioning='hive').to_table(
        columns=['source_id', 'm1'], filter=ds.field('source_id').isin(list(d.source_id))).to_pandas()
    d = d.merge(m1_nss.drop_duplicates('source_id').rename(columns={'m1': 'm1_nss'}), on='source_id', how='left')
    d['plx_c'] = d.parallax - d.tentative_parallax_bias.fillna(-0.06)
    d['rho_c'] = d.rho * d.parallax / d.plx_c
    d = choose_m1(d)
    d = d[d.M1.notna() & (d.rho_c > 1 - 2 * d.rho_err)]
    variants = {'nominal': {}, 'plx+0.02': {'dplx': 0.02}, 'M1x0.7': {'k_m1': 0.7}, 'MS+0.5mag': {'dmag': 0.5},
                'pire_cas': {'dplx': 0.02, 'k_m1': 0.7, 'dmag': 0.5}}
    for k, v in variants.items():
        d[f't_{k}'] = tension(d, **v)
    d.sort_values('t_nominal', ascending=False).to_csv(NSS / 'dark_tested.csv', index=False)
    single = d[(d[['t_plx+0.02', 't_M1x0.7', 't_MS+0.5mag']] > 3).all(axis=1)]
    print('M1 :', d.M1_src.value_counts().to_dict())
    print(f'test de l\'étoile cachée sur {len(d)} compagnons sombres après correction (f > 0,3 M☉ à 2σ) : '
          f'{(d.t_nominal > 5).sum()} à plus de 5σ ; {len(single)} > 3σ pour chaque systématique prise seule ; '
          f'{(d.t_pire_cas > 3).sum()} > 3σ dans le pire cas')
    print(single[['source_id', 'period', 'plx_c', 'M1', 'M1_src', 'f', 'rho_c', 'rho_err', 't_nominal', 't_pire_cas']]
          .round(2).to_string(index=False))
    assert CONTROLS['BH2'] in set(d[d.t_pire_cas > 3].source_id), 'contrôle positif raté : BH2 ne survit pas'
