#!/bin/sh
# Overnight hunt for one block. Each step resumes where it stopped: just rerun.
# Order required by the pre-registration: null -> injections -> frozen threshold -> hunt.
set -eu
cd "$(dirname "$0")"
PY="../.venv/bin/python -u"
mkdir -p hunt
# DATALINK=0: do not wait for the DataLink archive for sources missing from the CDN
W=${W:-$(($(sysctl -n hw.ncpu 2>/dev/null || nproc) - 1))}   # compute cores; W=6 for a quiet Mac

$PY hunt.py sample null 5000
$PY hunt.py sample hunt 2500
$PY hunt.py fetch hunt > hunt/fetch_hunt.log 2>&1 &      # network, while the null sample computes
FETCH=$!
$PY hunt.py fetch null
$PY hunt.py search null $W
$PY hunt.py inject 2 $W
[ -f hunt/threshold.json ] || $PY hunt.py freeze
wait $FETCH
$PY hunt.py search hunt $W
$PY hunt.py candidates
$PY summary.py $W
echo "PASS 1 DONE $(date)"
[ "${1:-}" = "pass2" ] || exit 0

# Second, wider pass, with the same frozen threshold
$PY hunt.py sample hunt 15000
$PY hunt.py fetch hunt
$PY hunt.py search hunt $W
$PY hunt.py candidates
$PY summary.py $W
echo "PASS 2 DONE $(date)"
