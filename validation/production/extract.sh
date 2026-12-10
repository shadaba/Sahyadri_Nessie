#!/bin/bash
# Extract the inputs of the production run (catalogue release v1.0) from the BGS cut-sky mocks:
#   full-sky targets, z < 0.4   (regions/<mock>_fullsky_z0.4.parquet)
#   training patches RA 100-140, Dec +-15, z < 0.4 (regions/<mock>_ra100-140_dec-15-15_z0.4.parquet)
# with SOURCE_ROW (row in the cut-sky file) and, for AbacusSummit, hosts converted to M200b.
#
#   bash extract.sh sahyadri WORK PYTHON        (swarm/pride/leap: /user1)
#   bash extract.sh abacus   WORK PYTHON PH...  (pawna)
set -euo pipefail
FAM=$1; W=$2; PY=$3; shift 3
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p $W/regions $W/logs
ex() {  # in out [args]
  local in=$1 out=$2; shift 2
  [ -s "$out" ] && { echo "exists: $out"; return; }
  nice $PY $HERE/extract_region.py "$in" "$out.tmp" "$@" > "$W/logs/$(basename $out .parquet).extract.log" 2>&1
  mv "$out.tmp" "$out"; echo "done: $out"
}
if [ "$FAM" = sahyadri ]; then
  M=/user1/shadab/sahyadri_mocks/outputs/cutsky
  for r in 3 4 5; do for s in satnfw satparticles; do
    in=$M/BGS_cutsky_Sahyadri_L200N2048_r${r}_snap82_fitv01spec_${s}_z0.6_r20.2_seed1.parquet
    ex $in $W/regions/r${r}_${s}_fullsky_z0.4.parquet --ra 0 360 --dec -90 90 --zmax 0.4 &
    if [ $s = satnfw ] && [ $r != 5 ]; then
      ex $in $W/regions/r${r}_${s}_ra100-140_dec-15-15_z0.4.parquet --zmax 0.4 &
    fi
  done; wait; done
else
  M=/user/shadab/sahyadri_mocks/outputs
  for ph in "$@"; do
    tag=AbacusSummit_small_c000_ph${ph}_z0.200_fit8phfsat3_unres_z0.6_r20.2
    in=$M/cutsky_small/BGS_cutsky_${tag}_seed1.parquet
    halo=$M/halo_cutsky_small/HALO_cutsky_${tag}_m0.3_seed1.parquet
    ex $in $W/regions/ab${ph}_fullsky_z0.4.parquet --ra 0 360 --dec -90 90 --zmax 0.4 \
       --halo-cutsky $halo --delta-mean 77.12528578648457
    if [ $ph = 3000 ] || [ $ph = 3001 ]; then
      ex $in $W/regions/ab${ph}_ra100-140_dec-15-15_z0.4.parquet --zmax 0.4 \
         --halo-cutsky $halo --delta-mean 77.12528578648457
    fi
  done
fi
echo ALLDONE
