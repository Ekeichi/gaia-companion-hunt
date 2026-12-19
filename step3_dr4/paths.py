"""Où vivent les dépôts tiers et les données : le seul fichier qui dépend de la machine.

Par défaut tout est sous la racine du repo (vendor/, data/), rempli par ./setup.sh.
GAIA_HUNT_DATA pointe ailleurs, pour partager un seul cache entre plusieurs worktrees.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = (HERE.parent / Path(os.environ.get('GAIA_HUNT_DATA', '.')).expanduser()).resolve()  # relatif = depuis la racine
VENDOR = BASE / 'vendor'
EPOCHALYPSE = VENDOR / 'epochalypse'
EXOPLANETLAB = VENDOR / 'ExoPlanetLab'
BH3 = VENDOR / 'gaia-bhthree'                   # epochast.dat, epochrv.dat (ESA)
DR4_EPOCHS = BASE / 'data' / 'dr4_epochs'       # un EPOCH_<source_id>.xml par source
PRERELEASE = (EPOCHALYPSE / 'analysis' / 'data' / 'dr4_prerelease'
              / 'GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml')

for _p in (EPOCHALYPSE / 'src', EXOPLANETLAB):
    if not _p.is_dir():
        sys.exit(f'{_p} manquant : lancer ./setup.sh (ou régler GAIA_HUNT_DATA)')
    if str(_p) not in sys.path:
        sys.path.append(str(_p))    # après le dossier du script : nos modules passent en premier
