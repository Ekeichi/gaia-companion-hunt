import numpy as np
import sys
sys.path.insert(0, '/Users/antoine/gaia_bh3/mine')
from bh3_fitter import ti_to_elements, elements_to_ti, orbit_xy

# my fitted Thiele-Innes, in MY column order (A=Xsinpsi, F=Xcospsi, B=Ysinpsi, G=Ycospsi)
cols = dict(Xsin=10.75238, Xcos=2.34711, Ysin=-17.01077, Ycos=20.66890)
print("fitted columns:", cols)

# ---- convention 1: standard (A=Xsin, B=Ysin, F=Xcos, G=Ycos)
A1, B1, F1, G1 = cols['Xsin'], cols['Ysin'], cols['Xcos'], cols['Ycos']
a1, i1, O1, w1 = ti_to_elements(A1, B1, F1, G1)
print(f"\n[std order]  A={A1:.5f} B={B1:.5f} F={F1:.5f} G={G1:.5f}")
print(f"  -> a={a1:.4f}  i={np.degrees(i1):.4f}  Om={np.degrees(O1)%360:.4f}  w={np.degrees(w1)%360:.4f}")
r = elements_to_ti(a1, i1, O1, w1)
print(f"  round-trip A={r[0]:.5f} B={r[1]:.5f} F={r[2]:.5f} G={r[3]:.5f}")

# ---- convention 2: notebook / kepmodel numbering (A=Xcos, B=Xsin, F=Ycos, G=Ysin)
A2, B2, F2, G2 = cols['Xcos'], cols['Xsin'], cols['Ycos'], cols['Ysin']
a2, i2, O2, w2 = ti_to_elements(A2, B2, F2, G2)
print(f"\n[kep order]  A={A2:.5f} B={B2:.5f} F={F2:.5f} G={G2:.5f}")
print(f"  -> a={a2:.4f}  i={np.degrees(i2):.4f}  Om={np.degrees(O2)%360:.4f}  w={np.degrees(w2)%360:.4f}")
r2 = elements_to_ti(a2, i2, O2, w2)
print(f"  round-trip A={r2[0]:.5f} B={r2[1]:.5f} F={r2[2]:.5f} G={r2[3]:.5f}")

# ---- which convention reproduces the notebook's reported Campbell elements?
for tag, (a, i, O, w) in {'std': (a1, i1, O1, w1), 'kep': (a2, i2, O2, w2)}.items():
    print(f"  {tag}: i={np.degrees(i)%180:.3f} (nb: 110.589)  w={np.degrees(w)%360:.3f} (nb: 77.852)  "
          f"Om={np.degrees(O)%360:.3f} (nb: 136.217)")
