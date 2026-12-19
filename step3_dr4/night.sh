#!/bin/sh
# La chasse de nuit d'un bloc. Chaque étape reprend où elle s'était arrêtée : relancer suffit.
# Ordre imposé par le pré-enregistrement : null -> injections -> seuil gelé -> hunt.
set -eu
cd "$(dirname "$0")"
PY="../.venv/bin/python -u"
mkdir -p hunt
# DATALINK=0 : ne pas attendre l'archive DataLink pour les sources absentes du CDN
W=${W:-$(($(sysctl -n hw.ncpu 2>/dev/null || nproc) - 1))}   # cœurs de calcul ; W=6 pour un Mac silencieux

$PY hunt.py sample null 5000
$PY hunt.py sample hunt 2500
$PY hunt.py fetch hunt > hunt/fetch_hunt.log 2>&1 &      # réseau, pendant que le null calcule
FETCH=$!
$PY hunt.py fetch null
$PY hunt.py search null $W
$PY hunt.py inject 2 $W
[ -f hunt/threshold.json ] || $PY hunt.py freeze
wait $FETCH
$PY hunt.py search hunt $W
$PY hunt.py candidates
$PY summary.py $W
echo "PASSE 1 TERMINÉE $(date)"
[ "${1:-}" = "pass2" ] || exit 0

# Deuxième passe, plus large, avec le même seuil gelé
$PY hunt.py sample hunt 15000
$PY hunt.py fetch hunt
$PY hunt.py search hunt $W
$PY hunt.py candidates
$PY summary.py $W
echo "PASSE 2 TERMINÉE $(date)"
