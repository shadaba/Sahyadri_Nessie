#!/bin/bash
# GAMA-like mocks for one family: extract each full-sky mock (z < 0.4), cut r < 19.8, write the
# n(z), the training patch (training mocks only) and NCOPY rotated GAMA footprints, delete the
# full-sky region again.
#   bash make_gama_mocks.sh sahyadri WORK PYTHON NCOPY NPAR    (swarm/pride/leap: /user1)
#   bash make_gama_mocks.sh abacus   WORK PYTHON NCOPY NPAR    (pawna)
set -uo pipefail
FAM=$1; W=$2; PY=$3; NC=$4; NPAR=${5:-3}
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p $W/mocks $W/tmp $W/logs
one() {  # name input [extract args]
  local name=$1 in=$2; shift 2
  local reg=$W/tmp/${name}_fullsky.parquet train=""
  case $name in r3_satnfw|r4_satnfw|ab3000|ab3001) train=--train;; esac
  if [ ! -s $W/mocks/${name}_g$(printf %02d $((NC-1))).parquet ]; then
    nice $PY $HERE/extract_region.py $in $reg.tmp --ra 0 360 --dec -90 90 --zmax 0.4 "$@" && mv $reg.tmp $reg &&
    nice $PY $HERE/gama/gama_mocks.py $reg $W/mocks $name $NC $train --seed $(( $(echo $name | cksum | cut -d' ' -f1) % 100000 ))
    echo "$name exit $?"
    rm -f $reg $reg.tmp
  else
    echo "$name exists"
  fi
}
export -f one; export W HERE PY NC
if [ "$FAM" = sahyadri ]; then
  M=/user1/shadab/sahyadri_mocks/outputs/cutsky
  for r in 3 4 5; do for s in satnfw satparticles; do
    echo "r${r}_${s} $M/BGS_cutsky_Sahyadri_L200N2048_r${r}_snap82_fitv01spec_${s}_z0.6_r20.2_seed1.parquet"
  done; done
else
  M=/user/shadab/sahyadri_mocks/outputs
  for ph in 3000 3001 3002 3003 3004 3005 3007 3009 3011 3012; do
    tag=AbacusSummit_small_c000_ph${ph}_z0.200_fit8phfsat3_unres_z0.6_r20.2
    echo "ab${ph} $M/cutsky_small/BGS_cutsky_${tag}_seed1.parquet --halo-cutsky $M/halo_cutsky_small/HALO_cutsky_${tag}_m0.3_seed1.parquet --delta-mean 77.12528578648457"
  done
fi | xargs -P $NPAR -L 1 bash -c 'one "$0" "$@" > $W/logs/mock_$0.log 2>&1; tail -1 $W/logs/mock_$0.log'
echo ALLDONE
