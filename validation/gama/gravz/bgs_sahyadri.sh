#!/bin/bash
# leap: Sahyadri GAMA-footprint copies at a DESI-BGS magnitude limit, with potentials attached.
#   bash bgs_sahyadri.sh OUT RMAX PYTHON [NPAR=3]
# For r3, r4, r5 x satnfw, satparticles: extract the full-sky cut-sky (z < 0.4) -> gama_mocks.py with
# --rmax RMAX, 10 copies (same seeds and --train flags as the GAMA-depth copies, so the footprints are
# identical) -> gravz_phi.py on the copies. Writes OUT/mocks/<name>_{g00..g09,nz,train}.parquet|csv and
# OUT/phi/<copy>_phi.npz; the full-sky extraction is deleted.
set -uo pipefail
OUT=$1; RMAX=$2; PY=$3; NPAR=${4:-3}
HERE=$(cd "$(dirname "$0")/../.." && pwd)          # .../validation
C=/user1/shadab/sahyadri_mocks/outputs/cutsky
mkdir -p $OUT/mocks $OUT/phi $OUT/tmp $OUT/logs
one() {
  local name=$1 in=$2 reg=$OUT/tmp/$1_fullsky.parquet train=""
  case $name in r3_satnfw|r4_satnfw) train=--train;; esac
  {
    if [ ! -s $OUT/mocks/${name}_g09.parquet ]; then
      nice $PY $HERE/extract_region.py $in $reg.tmp --ra 0 360 --dec -90 90 --zmax 0.4 && mv $reg.tmp $reg &&
      nice $PY $HERE/gama/gama_mocks.py $reg $OUT/mocks $name 10 $train --rmax $RMAX \
           --seed $(( $(echo $name | cksum | cut -d' ' -f1) % 100000 ))
      rm -f $reg $reg.tmp
    fi
    nice $PY $HERE/gama/gravz/gravz_phi.py $in $OUT/phi $OUT/mocks/${name}_g??.parquet
  } > $OUT/logs/sah_$name.log 2>&1
  echo "$name exit $?"
}
export -f one; export OUT RMAX PY HERE
for r in 3 4 5; do for s in satnfw satparticles; do
  echo "r${r}_${s} $C/BGS_cutsky_Sahyadri_L200N2048_r${r}_snap82_fitv01spec_${s}_z0.6_r20.2_seed1.parquet"
done; done | xargs -P $NPAR -L 1 bash -c 'one "$0" "$1"'
echo SAHDONE
