#!/bin/sh
# 10" cone on recent VizieR journal catalogues, split by volume prefix (the CfA mirror cuts long answers).
# usage: vizier_chunks.sh OUTDIR            -> runs all chunks, 6 in parallel
#        vizier_chunks.sh OUTDIR one SOURCE -> worker for one chunk; prints "SOURCE complete|truncated tables=N"
OUT=$1; mkdir -p "$OUT"
if [ "$2" = one ]; then
  s=$3; f="$OUT/$(echo "$s" | tr '/+*' '_p_').tsv"
  enc=$(python3 -c 'import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1],safe=""))' "$s")
  curl -sS -m 400 "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=$enc&-c=009.79672+%2B00.29420&-c.rs=10&-out.max=20&-out.add=_r" -o "$f" 2>/dev/null; rc=$?
  st=complete; [ $rc -ne 0 ] && st="truncated(curl$rc)"  # empty tables end on #Column lines, so only curl's rc tells truncation
  echo "$s $st tables=$(grep -c '^#Table' "$f")"; exit 0
fi
for s in 'J/AJ/15*' 'J/AJ/16*' 'J/AJ/17*' 'J/ApJS/24*' 'J/ApJS/25*' 'J/ApJS/26*' 'J/ApJS/27*' 'J/ApJS/28*' \
  'J/A+A/62*' 'J/A+A/63*' 'J/A+A/64*' 'J/A+A/65*' 'J/A+A/66*' 'J/A+A/67*' 'J/A+A/68*' 'J/A+A/69*' 'J/A+A/70*' 'J/A+A/71*' \
  'J/MNRAS/48*' 'J/MNRAS/49*' 'J/MNRAS/50*' 'J/MNRAS/51*' 'J/MNRAS/52*' 'J/MNRAS/53*' 'J/MNRAS/54*' \
  'J/ApJ/87*' 'J/ApJ/88*' 'J/ApJ/89*' 'J/ApJ/90*' 'J/ApJ/91*' 'J/ApJ/92*' 'J/ApJ/93*' 'J/ApJ/94*' 'J/ApJ/95*' \
  'J/ApJ/96*' 'J/ApJ/97*' 'J/ApJ/98*' 'J/ApJ/99*' 'J/ApJ/10*' 'J/other/RAA*' 'J/PASP/13*' 'J/AcA/7*' 'J/PASJ/7*' 'B/*' 'V/*' 'III/*' 'J/AJ/14*' 'J/AJ/13*' 'J/A+A/61*' 'J/A+A/60*' 'J/A+A/59*' 'J/ApJS/23*' 'J/ApJS/22*'; do
  echo "$s"; done | xargs -n1 -P6 sh "$0" "$OUT" one
