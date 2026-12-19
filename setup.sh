#!/bin/sh
# Prépare tout ce qu'il faut pour exécuter le repo : Python 3.11 + paquets figés,
# dépôts tiers à des commits figés (vendor/), dossier des époques DR4 (data/).
# GAIA_HUNT_DATA (optionnel) met vendor/ et data/ ailleurs, à partager entre worktrees.
set -eu
cd "$(dirname "$0")"
BASE="${GAIA_HUNT_DATA:-$PWD}"

[ -x .venv/bin/python ] || uv venv --python 3.11 .venv
uv pip install --python .venv -q -r requirements.txt

clone() {  # url commit dossier
  d="$BASE/vendor/$3"
  [ -d "$d/.git" ] || { git init -q "$d"; git -C "$d" remote add origin "$1"; }
  git -C "$d" fetch -q --depth 1 origin "$2"
  git -C "$d" checkout -q FETCH_HEAD
}
clone https://github.com/hobbsSe/ExoPlanetLab.git 05685a6a6d169217eb7e93f3f764530d0968a75d ExoPlanetLab  # GPL-3.0
clone https://github.com/dyahalomi/epochalypse.git e3a188debd5f7b4f36c79b2d943107e1131a8add epochalypse  # pre-release ESA (12 sources), pour les tests
clone https://github.com/esa/gaia-bhthree.git c5c7165bd13ca7bdad0454719b10c5637b4b2d32 gaia-bhthree
mkdir -p "$BASE/data/dr4_epochs"
echo "OK. Vérifier : cd step3_dr4 && ../.venv/bin/python test_suite.py"
