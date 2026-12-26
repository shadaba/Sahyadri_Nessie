#!/bin/bash
# leap: export the DR1 fibre assignment of the 9 group-finder mocks for one sky box, and cut the
# Sahyadri region files with it (Abacus regions are cut on pawna, where their halo cut-skies are).
#   bash fba_leap.sh OUT PYTHON "RA0 RA1" "DEC0 DEC1" ZMAX [K=0] [TRACER=BGS_BRIGHT] [TAG=]
# -> OUT/fba/<m><TAG>_fba.parquet (all 9) and OUT/regions/<m><TAG>_k<K>.parquet (6 Sahyadri)
# TRACER may be a comma list (BGS_BRIGHT,BGS_FAINT,BGS_FAINT_HIP); TAG e.g. -bf
set -uo pipefail
OUT=$1; PY=$2; RA=$3; DEC=$4; ZMAX=$5; K=${6:-0}; TR=${7:-BGS_BRIGHT}; TAG=${8:-}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SRC=/user1/shadab/sahyadri_mocks/outputs/cutsky
mkdir -p $OUT/fba $OUT/regions $OUT/logs
for m in r3_satnfw r3_satparticles r4_satnfw r4_satparticles r5_satnfw r5_satparticles ab3000 ab3001 ab3002; do (
  case $m in
    ab*) fm=abacus_small_c000_ph${m#ab};;
    *)   r=${m%%_*}; fm=sahyadri_L200N2048_${r}_${m#*_};;
  esac
  f=$OUT/fba/${m}${TAG}_fba.parquet
  [ -s $f ] || nice $PY $HERE/fba/fba_export.py $fm $f --tracer $TR --ra $RA --dec $DEC --zmax $ZMAX || exit 1
  if [[ $m != ab* ]]; then
    r=${m%%_*}
    nice $PY $HERE/extract_region.py $SRC/BGS_cutsky_Sahyadri_L200N2048_${r}_snap82_fitv01spec_${m#*_}_z0.6_r20.2_seed1.parquet \
      $OUT/regions/${m}${TAG}_k${K}.parquet --ra $RA --dec $DEC --zmax $ZMAX --fba $f --fba-k $K || exit 1
  fi
  echo "$m exit 0" ) > $OUT/logs/leap_$m$TAG.log 2>&1 &
  sleep 2
done; wait
for m in r3_satnfw r3_satparticles r4_satnfw r4_satparticles r5_satnfw r5_satparticles ab3000 ab3001 ab3002; do tail -n1 $OUT/logs/leap_$m$TAG.log; done
