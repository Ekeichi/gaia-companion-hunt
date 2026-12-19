"""Shared loader: merge the CMD isochrone tables (6 photometric systems, A_V = 0 and 1) into one dict of arrays.
Bands are absolute mags at A_V=0 (key 'B') and per-star extinction per unit A_V (key 'kB')."""
import numpy as np, os
ISO = os.environ.get('ISODIR', os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'data', 'hd245040'), 'iso'))
SYS = {'ubvrijhk': ['Umag', 'Bmag', 'Vmag', 'Rmag', 'Imag'], 'TESS_2mass': ['TESSmag'], 'gaiaEDR3': ['Gmag', 'G_BPmag', 'G_RPmag'],
       '2mass_spitzer_wise': ['Jmag', 'Hmag', 'Ksmag', 'W1mag', 'W2mag', 'W3mag', 'W4mag'],
       'galex_sloan': ['umag', 'gmag', 'rmag', 'imag', 'zmag'], 'gaia_tycho2_2mass': ['B_Tmag', 'V_Tmag']}


def _load(fn):
    hdr = next(l for l in open(fn) if l.startswith('# Zini'))[1:].split()
    D = np.genfromtxt(fn, comments='#')
    return {h: D[:, i] for i, h in enumerate(hdr)}


def load():
    out = None
    for s, bands in SYS.items():
        a0, a1 = _load(f'{ISO}/{s}_av0.0.dat'), _load(f'{ISO}/{s}_av1.0.dat')
        if out is None:
            out = {k: a0[k] for k in ('logAge', 'Mini', 'Mass', 'logL', 'logTe', 'logg', 'label', 'MH')}
        assert np.allclose(a0['Mini'], out['Mini']) and np.allclose(a1['Mini'], out['Mini'])  # same rows in every table
        for b in bands:
            k = b[:-3]
            k = {'u': 'u_s', 'g': 'g_s', 'r': 'r_s', 'i': 'i_s', 'z': 'z_s'}.get(k, k) if s == 'galex_sloan' else k
            out[k] = a0[b]
            out['k' + k] = a1[b] - a0[b]
    out['Teff'] = 10**out['logTe']
    out['Rad'] = np.sqrt(10**out['logL']) / (out['Teff'] / 5772)**2
    return out


def ms_star(I, la, m):
    """Interpolate all columns for a main-sequence/subgiant (label<=2) star of initial mass m on isochrone logAge=la."""
    idx = np.where(np.isclose(I['logAge'], la, atol=1e-3) & (I['label'] <= 2))[0]
    mi = I['Mini'][idx]
    if m > mi.max():
        return None
    return {k: np.interp(m, mi, v[idx]) for k, v in I.items()}
