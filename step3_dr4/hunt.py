#!/usr/bin/env python3
"""La chasse DR4, de bout en bout, avec la recherche validée (dr4lib) et le
protocole gelé dans preregistration.json.

  hunt.py sample null|hunt N    zones HEALPix-6 tirées au hasard jusqu'à N étoiles -> hunt/<nom>.csv
  hunt.py fetch null|hunt       époques DataLink           -> data/dr4_epochs/
  hunt.py search null|hunt [W]  recherche, W processus     -> hunt/<nom>_search.csv
  hunt.py inject [K] [W]        K orbites injectées par étoile null -> hunt/inject.csv
  hunt.py freeze                seuil depuis le null seul  -> hunt/threshold.json
  hunt.py candidates            hunt au-dessus du seuil    -> hunt/candidates.csv

Statistique de décision : F = Δχ² / s_tr, où s_tr est le χ² réduit des résidus moyennés
par transit après l'orbite. F ne dépend pas d'un bruit sous-estimé, même corrélé au sein
d'un transit (Δχ² et s_tr grandissent ensemble), alors que l'échantillon hunt est choisi
justement pour son excès de bruit.

Tout est reprenable : une source déjà traitée n'est pas recalculée.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')      # un cœur par processus, pas de sursouscription
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import dr4_fetch as F
from paths import DR4_EPOCHS, HERE

OUT = HERE / 'hunt'
DAY = 365.25
NU_PREC = DAY / 62.97                    # précession de l'axe de rotation de Gaia, en cycles/an
BASE_Q = """
SELECT gs.source_id, gs.ra, gs.dec, gs.phot_g_mean_mag, gs.bp_rp, gs.parallax,
       gs.parallax_over_error, gs.ruwe, gs.astrometric_gof_al, gs.astrometric_excess_noise,
       gs.random_index
FROM gaiadr4.gaia_source AS gs
JOIN gaiadr4.all_source_flags AS fl ON fl.source_id = gs.source_id
WHERE fl.has_epoch_astrometry = 'true' AND fl.non_single_star = 0
  AND gs.phot_g_mean_mag BETWEEN 11 AND 15
  AND gs.parallax_over_error > 5
  AND gs.source_id >= {lo} AND gs.source_id < {hi}
  AND {cut}
"""
CUTS = {'null': 'gs.ruwe < 1.4 AND gs.astrometric_gof_al < 25',  # étoiles ordinaires, disjointes de hunt
        'hunt': '(gs.ruwe > 1.4 OR gs.astrometric_gof_al > 25)'}  # étoiles qu'il ajuste mal
# Tirage par zones : pixels HEALPix de niveau 6 (49 152, ~0,84 deg² chacun), dans un ordre aléatoire
# fixé. Le source_id encode le pixel (source_id >> 47), donc la requête passe par l'index de l'archive.
# (Un filtre sur random_index n'est pas indexé : > 60 s par requête ; TOP n renvoie une seule région.)
PIXELS = np.random.default_rng(20261219).permutation(12 * 4 ** 6)
FIELDS = ['source_id', 'n', 'n_tr', 'span_d', 'P_d', 'e', 'M0', 'a0', 'A', 'B', 'F', 'G',
          'chi2_null', 'chi2', 'dchi2', 's_tr', 'excess']
INJ_FIELDS = ['source_id', 'k', 'n', 'P_inj', 'e_inj', 'a_inj', 'snr2',
              'P_rec', 'e_rec', 'a_rec', 'chi2', 'dchi2', 's_tr']


def rows(name):
    p = OUT / f'{name}.csv'
    if not p.exists():
        return []
    with open(p) as fh:      # une ligne coupée par un arrêt brutal est ignorée, pas fatale
        return [r for r in csv.DictReader(fh) if None not in r and None not in r.values()]


def unique(recs, key=lambda r: r['source_id']):
    return list({key(r): r for r in recs}.values())


def append(path, fields, recs):
    new = not path.exists()
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(recs)


def log_error(what):
    append(OUT / 'errors.log.csv', ['when', 'what'], [dict(when=time.ctime(), what=what)])


def stat(r):
    """F : Δχ² ramené au χ² réduit par transit après l'orbite."""
    return float(r['dchi2']) / float(r['s_tr'])


def s_transit(d, fit, r):
    """χ² réduit des résidus moyennés par transit, après l'orbite (6 + 7 paramètres) :
    capte le bruit commun aux ~9 CCD d'un transit, que le χ² par CCD sous-estime."""
    res = d['r'] - fit.cols(r['P'], r['e'], r['M0']) @ r['p']
    o = np.argsort(d['t'])                     # les fichiers d'époques ne sont pas triés en temps
    lab = np.empty(len(o), int)
    lab[o] = np.cumsum(np.r_[0, np.diff(d['t'][o]) * DAY * 86400 > 60])   # un transit : ~40 s
    W = np.bincount(lab, 1 / d['sig'] ** 2)
    rb = np.bincount(lab, res / d['sig'] ** 2) / W
    return float(np.sum(W * rb ** 2) / max(len(W) - 13, 1)), len(W)


def check_prereg():
    """Le code qui tourne doit être celui que le pré-enregistrement décrit."""
    prereg = json.load(open(HERE / 'preregistration.json'))
    for f, key in (('dr4lib.py', 'dr4lib_sha256'), ('hunt.py', 'hunt_py_sha256')):
        if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != prereg[key]:
            sys.exit(f'{f} a changé depuis preregistration.json : refusé')
    return prereg


def _search(sid):
    import dr4lib as D
    try:
        d = D.residuals(sid)
        fit = D.Fit(d)
        r = fit.search()
        s_tr, n_tr = s_transit(d, fit, r)
    except Exception as exc:                          # journalisé, jamais avalé
        return None, f'{sid} {type(exc).__name__}: {exc}'
    Bc, Gc, Ac, Fc = r['p']                           # ordre des colonnes de dr4lib -> convention Gaia
    return dict(source_id=sid, n=r['n'], n_tr=n_tr, span_d=float(np.ptp(d['t'])) * DAY,
                P_d=r['P'] * DAY, e=r['e'], M0=r['M0'], a0=r['a0'], A=Ac, B=Bc, F=Fc, G=Gc,
                chi2_null=r['chi2_null'], chi2=r['chi2'], dchi2=r['dchi2'], s_tr=s_tr,
                excess=d['excess']), None


def _inject(job):
    """Orbite képlérienne aléatoire ajoutée aux résidus d'une étoile null.
    Exact car la projection est linéaire : résidus(d + o) = r + (I - H) o."""
    import dr4lib as D
    sid, k, seed = job
    rng = np.random.default_rng(seed)
    P = np.exp(rng.uniform(np.log(0.1), np.log(10.0)))           # an
    e = rng.uniform(0.0, 0.9)
    a = np.exp(rng.uniform(np.log(0.02), np.log(2.0)))            # mas
    inc, om, Om, M0 = np.arccos(rng.uniform(-1, 1)), *rng.uniform(0, 2 * np.pi, 3)
    A = a * (np.cos(om) * np.cos(Om) - np.sin(om) * np.sin(Om) * np.cos(inc))
    B = a * (np.cos(om) * np.sin(Om) + np.sin(om) * np.cos(Om) * np.cos(inc))
    Fc = -a * (np.sin(om) * np.cos(Om) + np.cos(om) * np.sin(Om) * np.cos(inc))
    G = -a * (np.sin(om) * np.sin(Om) - np.cos(om) * np.cos(Om) * np.cos(inc))
    try:
        d = D.residuals(sid)
        o = D.project(D.orbit_cols(P, e, M0, d['t'], d['psi']) @ [B, G, A, Fc], d['X'], d['K'])
        d['r'] = d['r'] + o                    # Δα* = B X + G Y, Δδ = A X + F Y (convention Gaia)
        fit = D.Fit(d)
        r = fit.search()
        s_tr = s_transit(d, fit, r)[0]
    except Exception as exc:
        return None, f'{sid}/{k} {type(exc).__name__}: {exc}'
    return dict(source_id=sid, k=k, n=r['n'], P_inj=P * DAY, e_inj=e, a_inj=a,
                snr2=float(np.sum(o * o / d['sig'] ** 2)),   # Δχ² sans bruit : l'axe honnête
                P_rec=r['P'] * DAY, e_rec=r['e'], a_rec=r['a0'], chi2=r['chi2'],
                dchi2=r['dchi2'], s_tr=s_tr), None


def run(fn, jobs, workers, path, fields):
    t0, nerr, buf = time.time(), 0, []
    try:
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(fn, j) for j in jobs]
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    rec, err = f.result()
                except Exception as exc:                 # processus mort : on note et on continue
                    rec, err = None, f'{type(exc).__name__}: {exc}'
                if err:
                    nerr += 1
                    log_error(err)
                else:
                    buf.append(rec)
                if len(buf) >= 50 or i == len(futs):
                    append(path, fields, buf)
                    buf = []
                    print(f'  {i}/{len(futs)}  {nerr} erreurs  {time.time() - t0:.0f}s', flush=True)
    finally:
        if buf:
            append(path, fields, buf)


def tail_threshold(x, fpr):
    """Seuil à un taux de faux positifs donné : empirique si résolu, sinon queue
    exponentielle ajustée sur les 5 % supérieurs (extrapolation, marquée comme telle)."""
    x = np.sort(np.asarray(x, float))
    if fpr * len(x) >= 3:
        return float(np.quantile(x, 1 - fpr)), 'empirique'
    top = x[int(0.95 * len(x)):]
    u, scale = top[0], np.mean(top - top[0])
    return float(u + scale * np.log(0.05 / fpr)), 'extrapolé (queue exponentielle, 5 % supérieurs)'


def mass2(a0, plx, P_d, M1):
    """Masse du compagnon (M☉) par la fonction de masse, compagnon supposé sombre."""
    f = (a0 / plx) ** 3 / (P_d / DAY) ** 2
    lo, hi = 1e-5, 1e4
    for _ in range(200):
        m = np.sqrt(lo * hi)
        lo, hi = (m, hi) if m ** 3 / (M1 + m) ** 2 < f else (lo, m)
    return m


def psi_dchi2(sid):
    """Gain de χ² d'un signal qui ne dépend que de l'angle de balayage (cos/sin kψ, k = 2..4) :
    double mal résolue ou défaut de calibration, que la recherche prend volontiers pour une orbite."""
    import dr4lib as D
    d = D.residuals(sid)
    E = np.column_stack([f(k * d['psi']) for k in (2, 3, 4) for f in (np.cos, np.sin)])
    w = 1 / d['sig'] ** 2
    return float(np.sum(w * d['r'] ** 2) - D._wls(D.project(E, d['X'], d['K']), d['r'], w)[0])


def scan_alias(P_d):
    """Fréquence à moins de 0,1 cycle/an d'un multiple de 1/an ou d'une bande latérale de la précession."""
    nu = DAY / P_d
    return min(abs(nu - round(nu)), abs(nu - NU_PREC - round(nu - NU_PREC))) < 0.1


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == 'sample':
        name, target = args[0], int(args[1])
        have = {r['source_id'] for r in rows(name)}
        done_pix = OUT / f'{name}_pixels.txt'
        seen = set(done_pix.read_text().split()) if done_pix.exists() else set()
        n0 = len(have)
        for pix in PIXELS:
            if len(have) >= target:
                break
            if str(pix) in seen:
                continue
            lo, hi = int(pix) << 47, int(pix + 1) << 47
            for attempt in range(3):
                txt = F.adql(BASE_Q.format(lo=lo, hi=hi, cut=CUTS[name]), timeout=120)
                if txt.startswith('source_id'):
                    break
                time.sleep(10 * (attempt + 1))
            else:
                log_error(f'sample {name} pixel {pix} : TAP a échoué 3 fois')
                continue
            new = [r for r in csv.DictReader(txt.splitlines()) if r['source_id'] not in have]
            if new:
                append(OUT / f'{name}.csv', list(new[0]), new)
                have.update(r['source_id'] for r in new)
            with open(done_pix, 'a') as fh:
                fh.write(f'{pix}\n')
            print(f'  pixel {pix} +{len(new)}  ({len(have)} au total)', flush=True)
        print(f'{len(have) - n0} nouvelles sources -> hunt/{name}.csv ({len(have)} au total)')
    elif cmd == 'fetch':
        ids = [int(r['source_id']) for r in rows(args[0])]
        ok, failed = F.fetch_epochs(ids, chunk=100)
        print(f'{len(ok)} en cache, {len(failed)} échecs')
    elif cmd == 'search':
        check_prereg()
        name, w = args[0], int(args[1]) if len(args) > 1 else os.cpu_count() - 1
        if name == 'hunt' and not (OUT / 'threshold.json').exists():
            sys.exit('pré-enregistrement : geler le seuil (hunt.py freeze) avant de chercher dans hunt')
        done = {int(r['source_id']) for r in rows(f'{name}_search')}
        ids = [int(r['source_id']) for r in unique(rows(name))]
        todo = [s for s in ids if s not in done and (DR4_EPOCHS / f'EPOCH_{s}.xml').exists()]
        print(f'{name}: {len(ids)} sources, {len(done)} déjà faites, {len(todo)} à faire')
        run(_search, todo, w, OUT / f'{name}_search.csv', FIELDS)
    elif cmd == 'inject':
        check_prereg()
        k, w = int(args[0]) if args else 3, int(args[1]) if len(args) > 1 else os.cpu_count() - 1
        done = {(int(r['source_id']), int(r['k'])) for r in rows('inject')}
        ids = [int(r['source_id']) for r in unique(rows('null_search'))]
        jobs = [(s, j, 1_000_003 * j + s % 1_000_000_007) for s in ids for j in range(k) if (s, j) not in done]
        print(f'{len(jobs)} injections')
        run(_inject, jobs, w, OUT / 'inject.csv', INJ_FIELDS)
    elif cmd == 'freeze':
        prereg = check_prereg()
        if (OUT / 'threshold.json').exists():
            sys.exit('seuil déjà gelé : hunt/threshold.json (le supprimer à la main pour recommencer)')
        null = np.array([stat(r) for r in unique(rows('null_search'))])
        if len(null) < prereg['min_null']:
            sys.exit(f'{len(null)} nuls < {prereg["min_null"]} : pas de seuil')
        out = dict(statistic='F = dchi2 / s_tr', n_null=len(null),
                   frozen_at=time.strftime('%Y-%m-%d %H:%M:%S %Z'),
                   dr4lib_sha256=prereg['dr4lib_sha256'], hunt_py_sha256=prereg['hunt_py_sha256'],
                   null_percentiles={q: float(np.quantile(null, q / 100)) for q in (50, 90, 99, 99.9)},
                   null_max=float(null.max()))
        for tier, fpr in prereg['tiers'].items():
            thr, how = tail_threshold(null, fpr)
            out[tier] = dict(fpr_per_star=fpr, F=thr, method=how)
        floor = max(out['candidat']['F'], out['null_max'])
        if out['fort']['F'] < floor:            # une queue lourde peut faire passer l'extrapolation sous l'empirique
            out['fort'].update(F=floor, method=out['fort']['method'] + ' ; relevé à max(candidat, max du null)')
        json.dump(out, open(OUT / 'threshold.json', 'w'), indent=1, ensure_ascii=False)
        print(json.dumps(out, indent=1, ensure_ascii=False))
    elif cmd == 'candidates':
        check_prereg()
        thr = json.load(open(OUT / 'threshold.json'))
        meta = {r['source_id']: r for r in rows('hunt')}
        cands = []
        for r in unique(rows('hunt_search')):
            s = stat(r)
            tier = ('fort' if s > thr['fort']['F'] else 'candidat' if s > thr['candidat']['F'] else None)
            if not tier:
                continue
            m, P, e, n = meta[r['source_id']], float(r['P_d']), float(r['e']), int(r['n'])
            dpsi = psi_dchi2(int(r['source_id']))
            flags = [f for f, bad in [
                ('signal en angle de balayage', dpsi > 0.5 * float(r['dchi2'])),
                ('P > 0,8 x durée des données', P > 0.8 * float(r['span_d'])),
                ('P < 40 j', P < 40),
                ('e au bord', e > 0.9),
                ('alias loi de balayage', scan_alias(P)),
                ('chi2/ddl après > 3', float(r['chi2']) / max(n - 13, 1) > 3)] if bad]
            plx = float(m['parallax'])
            cands.append(dict(source_id=r['source_id'], tier=tier, F=round(s, 1), dchi2=round(float(r['dchi2']), 1),
                              P_d=round(P, 2), e=round(e, 3), a0_mas=round(float(r['a0']), 4),
                              G=m['phot_g_mean_mag'], bp_rp=m['bp_rp'], parallax=plx, ruwe=m['ruwe'],
                              chi2_red_before=round(float(r['chi2_null']) / max(n - 6, 1), 2),
                              chi2_red_after=round(float(r['chi2']) / max(n - 13, 1), 2),
                              s_tr=round(float(r['s_tr']), 2), dchi2_psi=round(dpsi, 1),
                              M2_if_M1_1Msun=round(mass2(float(r['a0']), plx, P, 1.0), 4),
                              flags='; '.join(flags)))
        cands.sort(key=lambda c: -c['F'])
        p = OUT / 'candidates.csv'
        p.unlink(missing_ok=True)
        if cands:
            append(p, list(cands[0]), cands)
        print(f'{len(cands)} candidats -> hunt/candidates.csv '
              f'({sum(c["tier"] == "fort" for c in cands)} forts, '
              f'{sum(not c["flags"] for c in cands)} sans drapeau)')
    else:
        sys.exit(__doc__)
