"""Light-curve model of the inner 1.186-d EB: two limb-darkened spheres on a circular orbit + ellipsoidal (cos 4 pi phi) and
reflection (cos 2 pi phi) terms + third light (the giant). Fits (A) all free, (B) radii fixed to PARSEC dwarfs (a from Kepler).
Reports undiluted depths, i, r_a, r_b, J (TESS surface-brightness ratio) -> T_b/T_a, and the binary's TESS light fraction f_T."""
import numpy as np
from scipy.optimize import least_squares
import lc

R_ = np.linspace(0, 1, 401)[1:] - 0.00125                               # annuli mid-radii on the eclipsed star
U1, U2 = 0.28, 0.27                                                     # quadratic LD, TESS band, Teff~6000-6400 K (Claret 2017-like)


def blocked(z, p, u1=U1, u2=U2):
    """Fraction of the back star's flux hidden by a disk of radius p (units of back radius) at centre distance z."""
    mu = np.sqrt(1 - R_**2)
    I = 1 - u1 * (1 - mu) - u2 * (1 - mu)**2
    z = np.atleast_1d(z)[:, None]
    c = np.clip((R_**2 + z**2 - p**2) / (2 * R_ * np.maximum(z, 1e-9)), -1, 1)
    th = np.where(R_ + z <= p, np.pi, np.arccos(c))
    th = np.where(R_ >= z + p, 0, th)
    return (I * R_ * th).sum(1) / (np.pi * (I * R_).sum())


def model(ph, ph0, ra, rb, inc, J, f, aell, aref):
    phi = 2 * np.pi * (ph - ph0)                                          # phi = 0: star a eclipsed (primary)
    d = np.sqrt(np.sin(phi)**2 + (np.cos(np.radians(inc)) * np.cos(phi))**2)
    La, Lb = 1.0, J * (rb / ra)**2                                       # disk-integrated, same LD law
    front_b = np.cos(phi) > 0                                             # near phi=0, b is in front of a
    loss = np.where(front_b, La * blocked(d / ra, rb / ra), Lb * blocked(d / rb, ra / rb))
    B = (La + Lb - loss) / (La + Lb) - aell * np.cos(2 * phi) - aref * np.cos(phi)
    F = (1 - f) + f * B
    return F / F.mean() - 1


if __name__ == '__main__':
    secs = lc.load()
    ph, fb, eb, _ = lc.fold(secs, nb=300)
    eb = np.hypot(eb, 30e-6)
    i0 = np.argmin(fb)
    res = lambda p: (model(ph, *p) - fb) / eb
    best = None
    for f0 in (0.01, 0.02, 0.04, 0.08, 0.2):
        for inc0 in (75, 80, 85, 89):
            p0 = [ph[i0], 0.19, 0.17, inc0, 0.75, f0, 0.005, 0.0]
            r = least_squares(res, p0, bounds=([ph[i0] - 0.02, 0.05, 0.05, 60, 0.2, 0.003, -0.2, -0.2], [ph[i0] + 0.02, 0.45, 0.45, 90, 1.5, 1.0, 0.2, 0.2]))
            if best is None or r.cost < best.cost:
                best = r
    p = best.x; chi = 2 * best.cost; dof = len(fb) - len(p)
    names = ['ph0', 'r_a', 'r_b', 'inc', 'J', 'f_T', 'A_ell', 'A_ref']
    print(f'(A) free fit: chi2 = {chi:.1f} / dof {dof}')
    for n, v in zip(names, p):
        print(f'   {n:6s} = {v:.4f}')
    # profile over f_T: how well do the eclipse shapes constrain the dilution?
    print('\nprofile chi2 vs fixed binary light fraction f_T (others free):')
    prof = []
    for fT in (0.008, 0.010, 0.0125, 0.0145, 0.0165, 0.019, 0.022, 0.026, 0.03, 0.04, 0.06, 0.1):
        bb = None
        for inc0 in (70, 78, 84, 88):
            for r0 in (0.15, 0.2, 0.25):
                q0 = [p[0], r0, r0 * 0.9, inc0, p[4], p[6], p[7]]
                rr = least_squares(lambda q: (model(ph, q[0], q[1], q[2], q[3], q[4], fT, q[5], q[6]) - fb) / eb, q0,
                                   bounds=([p[0] - 0.01, 0.05, 0.05, 55, 0.2, -0.2, -0.2], [p[0] + 0.01, 0.48, 0.48, 90, 1.5, 0.2, 0.2]))
                if bb is None or rr.cost < bb.cost:
                    bb = rr
        q = bb.x
        prof.append((fT, 2 * bb.cost))
        x = np.linspace(0, 1, 4000, endpoint=False)
        und = model(x, q[0], q[1], q[2], q[3], q[4], 1.0, 0, 0)            # undiluted, spheres only
        near = lambda c: np.abs(((x - c + 0.5) % 1) - 0.5) < 0.01
        d1, d2 = und.max() - und[near(q[0])].min(), und.max() - und[near(q[0] + 0.5)].min()
        print(f'   f_T={fT:.4f}: chi2={2*bb.cost:7.1f}  r_a={q[1]:.3f} r_b={q[2]:.3f} i={q[3]:5.1f} J={q[4]:.3f}  '
              f'undiluted depths {d1*100:4.1f}% / {d2*100:4.1f}%  A_ell(undiluted)={q[5]*100:.2f}% (diluted {q[5]*fT*1e6:.0f} ppm)')
    # (B) radii from PARSEC (same age as giant) and a from Kepler; free: i, J, f_T, ellipsoidal, reflection, ph0
    G, RSUN, MSUN, DAY = 6.674e-11, 6.957e8, 1.989e30, 86400.
    print('\n(B) radii fixed to isochrone dwarfs:')
    for (Ma, Mb, Ra, Rb, lab) in [(1.15, 1.00, 1.16, 0.95, 'M=1.15+1.00, logt 9.2'), (1.20, 1.10, 1.24, 1.07, '1.20+1.10'),
                                   (1.10, 1.00, 1.07, 0.95, '1.10+1.00'), (1.25, 1.10, 1.33, 1.07, '1.25+1.10'), (1.17, 1.17, 1.18, 1.18, '1.17+1.17')]:
        a = (G * (Ma + Mb) * MSUN * (lc.P * DAY)**2 / (4 * np.pi**2))**(1 / 3) / RSUN
        ra, rb = Ra / a, Rb / a
        rr = least_squares(lambda q: (model(ph, q[0], ra, rb, q[1], q[2], q[3], q[4], q[5]) - fb) / eb, [p[0], 85, 0.75, 0.015, 0.003, 0],
                           bounds=([p[0] - 0.01, 55, 0.2, 0.002, -0.2, -0.2], [p[0] + 0.01, 90, 1.5, 1.0, 0.2, 0.2]))
        q = rr.x
        J = np.sqrt(np.diag(np.linalg.inv(rr.jac.T @ rr.jac)))
        print(f'   {lab:24s} a={a:.2f} Rsun r_a={ra:.3f} r_b={rb:.3f}: chi2={2*rr.cost:6.1f}  i={q[1]:5.2f}+-{J[1]:.2f}  J={q[2]:.3f}+-{J[2]:.3f}  '
              f'f_T={q[3]*100:.2f}+-{J[3]*100:.2f}%  A_ell(undiluted)={q[4]*100:.2f}% (diluted {q[4]*q[3]*1e6:.0f} ppm)')
