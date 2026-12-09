#!/bin/bash
# Run Nessie with given settings on the test region of all six Sahyadri cut-skies
# (r3, r4, r5 x satellites on NFW / on particles), one after another, writing match tables.
#
# bash run_all_mocks.sh OUTDIR b0=... r0=... nu=... [extra run_nessie.R args]
set -euo pipefail
BASE=/user1/shadab/sahyadri_nessie
OUTDIR=$1; shift
source /user1/shadab/miniforge3/etc/profile.d/conda.sh
conda activate $BASE/env
cd $BASE
mkdir -p $OUTDIR
for r in 3 4 5; do
  for s in satnfw satparticles; do
    Rscript Nessie/validation/run_nessie.R \
      region=outputs/r${r}_${s}_ra100-140_dec-15-15_z0.25.parquet \
      nz=outputs/nz_r${r}_${s}.csv out=$OUTDIR/r${r}_${s} tables=1 "$@"
  done
done
echo ALLDONE
