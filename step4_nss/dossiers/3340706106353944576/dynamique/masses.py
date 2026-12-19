"""Dynamical masses from LTTE amplitude A = M1/M2 + spectroscopic mass function + Gaia inclination; photocentre test
with raw / bias-corrected parallax; self-consistent dynamical parallax. Writes masses.json."""
import json
import numpy as np
from common import G, AU_KM, DAY

rng = np.random.default_rng(3)
N = 200000
ch = np.load('ltte_posterior.npy')
r = json.load(open('ltte_results.json'))
inc = np.radians(rng.normal(G['i'], G['si'], N))


def from_samples(A, K1, P, e):
    fm = 1.0361e-7 * (1 - e**2)**1.5 * K1**3 * P
    M2 = fm * (1 + A)**2 / np.sin(inc)**3
    a1 = K1 * P * DAY * np.sqrt(1 - e**2) / (2 * np.pi) / AU_KM / np.sin(inc)    # giant's orbit, au
    return fm, A * M2, M2, a1


c = ch[rng.integers(0, len(ch), N)]
sets = {
    # joint fit of the 23 Gaia epoch RVs + eclipse times (outer orbit free)
    'joint_RV+timing': (c[:, 3], c[:, 8], c[:, 4], c[:, 6]**2 + c[:, 7]**2),
    # Gaia DR4 orbit (K1, P, e with their errors) + A from the O-C fit with the Gaia orbit fixed
    'gaia_orbit+A_fixedfit': (rng.normal(r['baseline']['ltte']['p'][3], r['baseline']['ltte']['e'][3], N),
                              rng.normal(G['K1'], G['sK1'], N), rng.normal(G['P'], G['sP'], N), rng.normal(G['e'], G['se'], N)),
}
pct = lambda x: [round(float(np.median(x)), 4), round(float(np.median(x) - np.percentile(x, 16)), 4), round(float(np.percentile(x, 84) - np.median(x)), 4)]
out = {}
# a0 / parallax with their Gaia correlation (0.95, from the NSS correlation vector)
cov = np.array([[G['sa0']**2, 0.95 * G['sa0'] * G['splx']], [0.95 * G['sa0'] * G['splx'], G['splx']**2]])
a0, plx = rng.multivariate_normal([G['a0'], G['plx']], cov, N).T
MG_PAIR = rng.normal(3.3, 0.3, N)        # inner pair, G band (PARSEC, ~1.0-1.25 Msun stars at 1.2-1.6 Gyr; first-agent isochrone)
AG = rng.normal(0.53, 0.10, N); GMAG = 9.3148
for k, (A, K1, P, e) in sets.items():
    fm, M1, M2, a1 = from_samples(A, K1, P, e)
    a = a1 * (1 + A)
    o = dict(A=pct(A), fM=pct(fm), M1=pct(M1), M2=pct(M2), Mtot=pct(M1 + M2), a_rel_au=pct(a), a_rel_rsun=pct(a * 215.032))
    for lab, pp in (('raw', plx), ('corr', plx - G['plx_bias'])):
        rho = a0 / pp / a1
        beta = (1 - rho) / (1 + A)                  # G-band light fraction of the inner pair from the photocentre
        o[f'rho_{lab}'] = pct(rho); o[f'beta_{lab}'] = pct(beta)
    # expected beta for the pair given distance d: solve a0*d = a1 - beta(d)*a with beta from MG_PAIR and the giant's M_G
    d = np.full(N, 815.0)
    for _ in range(30):
        MGg = GMAG - AG - 5 * np.log10(d / 10)          # total system M_G at distance d (giant + pair)
        beta_exp = 10**(-0.4 * (MG_PAIR - MGg))          # fraction of total G flux from the pair
        d = (a1 - beta_exp * a) / (a0 / 1000)            # pc (a0 in arcsec)
    o['beta_expected_isochrone'] = pct(beta_exp)
    o['parallax_dynamical_mas'] = pct(1000 / d)
    out[k] = o
    print(f'[{k}] A {o["A"]}  f(M) {o["fM"]}  M1 {o["M1"]}  M2 {o["M2"]}  a {o["a_rel_au"]} au')
    print(f'      rho raw {o["rho_raw"]} -> beta {o["beta_raw"]};  rho corr {o["rho_corr"]} -> beta {o["beta_corr"]};  expected beta {o["beta_expected_isochrone"]}')
    print(f'      self-consistent dynamical parallax {o["parallax_dynamical_mas"]} mas  (raw {G["plx"]:.4f}, corrected {G["plx"] - G["plx_bias"]:.4f} +- {G["splx"]:.4f})')
json.dump(out, open('masses.json', 'w'), indent=1)
