"""Where third-party repos and data live: the only machine-dependent file.

By default everything is under the repo root (vendor/, data/), filled by ./setup.sh.
GAIA_HUNT_DATA points elsewhere, to share one cache between several worktrees.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = (HERE.parent / Path(os.environ.get('GAIA_HUNT_DATA', '.')).expanduser()).resolve()  # relative = from the repo root
VENDOR = BASE / 'vendor'
EPOCHALYPSE = VENDOR / 'epochalypse'
EXOPLANETLAB = VENDOR / 'ExoPlanetLab'
BH3 = VENDOR / 'gaia-bhthree'                   # epochast.dat, epochrv.dat (ESA)
DR4_EPOCHS = BASE / 'data' / 'dr4_epochs'       # one EPOCH_<source_id>.xml per source
PRERELEASE = (EPOCHALYPSE / 'analysis' / 'data' / 'dr4_prerelease'
              / 'GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml')

for _p in (EPOCHALYPSE / 'src', EXOPLANETLAB):
    if not _p.is_dir():
        sys.exit(f'{_p} missing: run ./setup.sh (or set GAIA_HUNT_DATA)')
    if str(_p) not in sys.path:
        sys.path.append(str(_p))    # after the script's folder: our modules take precedence
