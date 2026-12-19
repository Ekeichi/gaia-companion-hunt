#!/bin/bash
# Fetch PARSEC v1.2S isochrones (CMD 3.9), [M/H]=-0.1, logAge 9.0-9.45, A_V=0 and 1 (per-star coefficients). usage: get_iso.sh <outdir>
out=$1; U=https://stev.oapd.inaf.it/cgi-bin/cmd_3.9
for s in ubvrijhk 2mass_spitzer_wise TESS_2mass gaiaEDR3 galex_sloan gaia_tycho2_2mass; do for av in 0.0 1.0; do
  html=$(curl -sS -m 180 "$U" -d cmd_version=3.9 -d track_omegai=0.00 -d track_parsec=parsec_CAF09_v1.2S -d track_colibri=parsec_CAF09_v1.2S_S_LMC_08_web \
   -d track_postagb=no -d n_inTPC=10 -d eta_reimers=0.2 -d kind_interp=1 -d kind_postagb=-1 -d photsys_version=YBCnewVega \
   -d photsys_file=YBC_tab_mag_odfnew/tab_mag_$s.dat -d dust_sourceM=dpmod60alox40 -d dust_sourceC=AMCSIC15 -d kind_mag=2 -d kind_dust=0 \
   -d extinction_av=$av -d extinction_coeff=variable -d extinction_curve=cardelli -d kind_LPV=4 -d imf_file=tab_imf/imf_kroupa_orig.dat \
   -d isoc_isagelog=1 -d isoc_lagelow=9.0 -d isoc_lageupp=9.45 -d isoc_dlage=0.025 -d isoc_ismetlog=1 -d isoc_metlow=-0.1 -d isoc_metupp=-0.1 \
   -d isoc_dmet=0.0 -d output_kind=0 -d output_evstage=1 -d submit_form=Submit)
  link=$(echo "$html" | grep -o 'output[0-9]*\.dat' | head -1)
  curl -sS -m 180 "https://stev.oapd.inaf.it/tmp/$link" -o "$out/${s}_av$av.dat" && echo "$s $av $link"
done; done
