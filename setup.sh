#!/bin/sh
# Sets up everything needed to run the repo: Python 3.11 + pinned packages,
# third-party repos at pinned commits (vendor/), DR4 epoch folder (data/).
# GAIA_HUNT_DATA (optional) puts vendor/ and data/ elsewhere, to share between worktrees.
set -eu
cd "$(dirname "$0")"
BASE="${GAIA_HUNT_DATA:-$PWD}"

[ -x .venv/bin/python ] || uv venv --python 3.11 .venv
uv pip install --python .venv -q -r requirements.txt

clone() {  # url commit folder
  d="$BASE/vendor/$3"
  [ -d "$d/.git" ] || { git init -q "$d"; git -C "$d" remote add origin "$1"; }
  git -C "$d" fetch -q --depth 1 origin "$2"
  git -C "$d" checkout -q FETCH_HEAD
}
clone https://github.com/hobbsSe/ExoPlanetLab.git 05685a6a6d169217eb7e93f3f764530d0968a75d ExoPlanetLab  # GPL-3.0
clone https://github.com/dyahalomi/epochalypse.git e3a188debd5f7b4f36c79b2d943107e1131a8add epochalypse  # ESA pre-release (12 sources), for the tests
clone https://github.com/esa/gaia-bhthree.git c5c7165bd13ca7bdad0454719b10c5637b4b2d32 gaia-bhthree
mkdir -p "$BASE/data/dr4_epochs"
echo "OK. Check: cd step3_dr4 && ../.venv/bin/python test_suite.py"
