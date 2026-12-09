#!/bin/bash
# Run Nessie with given settings on the test region of all six Sahyadri cut-skies
# (r3, r4, r5 x satellites on NFW / on particles), one after another, writing match tables.
#
# bash run_all_mocks.sh OUTDIR b0=... r0=... nu=... [extra run_nessie.R args]
# MOCKS="ab3000 ab3001" bash run_all_mocks.sh ... runs other region files instead
# (outputs/<mock>_ra100-140_dec-15-15_z0.25.parquet with outputs/nz_<mock>.csv).
set -euo pipefail
BASE=/user1/shadab/sahyadri_nessie
OUTDIR=$1; shift
source /user1/shadab/miniforge3/etc/profile.d/conda.sh
conda activate $BASE/env
cd $BASE
mkdir -p $OUTDIR
MOCKS=${MOCKS:-"r3_satnfw r3_satparticles r4_satnfw r4_satparticles r5_satnfw r5_satparticles"}
for m in $MOCKS; do
  Rscript Nessie/validation/run_nessie.R \
    region=outputs/${m}_ra100-140_dec-15-15_z0.25.parquet \
    nz=outputs/nz_${m}.csv out=$OUTDIR/${m} tables=1 "$@"
done
echo ALLDONE
