#!/bin/sh
# La chasse de nuit d'un bloc. Chaque étape reprend où elle s'était arrêtée : relancer suffit.
# Ordre imposé par le pré-enregistrement : null -> injections -> seuil gelé -> hunt.
set -eu
cd "$(dirname "$0")"
PY="../.venv/bin/python -u"
export JAX_PLATFORMS=cpu
mkdir -p hunt

$PY hunt.py sample null 5000
$PY hunt.py sample hunt 2500
$PY hunt.py fetch hunt > hunt/fetch_hunt.log 2>&1 &      # réseau, pendant que le null calcule
FETCH=$!
$PY hunt.py fetch null
$PY hunt.py search null
$PY hunt.py inject 2
[ -f hunt/threshold.json ] || $PY hunt.py freeze
wait $FETCH
$PY hunt.py search hunt
$PY hunt.py candidates
echo "PASSE 1 TERMINÉE $(date)"
[ "${1:-}" = "pass2" ] || exit 0

# Deuxième passe, plus large, avec le même seuil gelé
$PY hunt.py sample hunt 15000
$PY hunt.py fetch hunt
$PY hunt.py search hunt
$PY hunt.py candidates
echo "PASSE 2 TERMINÉE $(date)"
