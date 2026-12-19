#!/bin/sh
# tap.sh <name> "<ADQL>"  -> tap/<name>.csv (Gaia archive, synchronous query)
curl -sS -m 120 -G https://gea.esac.esa.int/tap-server/tap/sync --data-urlencode "REQUEST=doQuery" \
  --data-urlencode "LANG=ADQL" --data-urlencode "FORMAT=csv" --data-urlencode "QUERY=$2" -o "tap/$1.csv"
echo "== $1"; head -c 3000 "tap/$1.csv"; echo
