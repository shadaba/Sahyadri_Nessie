#!/bin/bash
# One GAMA-like copy per AbacusSummit small-box phase, grouped and measured (group-galaxy wp), for a
# mock covariance from independent boxes. Per phase: extract full sky z < 0.4 -> one rotated GAMA
# footprint at r < 19.8 (gama_mocks.py, NCOPY = 1) -> group with T_ab3000 (truth off) -> wp_groups.py
# -> delete the extraction, the mock copy and the run directory (kept: groups, members, nz, wp).
#   bash abacus_all.sh WORK ENV_PREFIX NPAR [PHASE_REGEX]
# Phases already done (wp file present) are skipped; the 10 phases with 5 copies (3000-3012) are left
# out (their g00 copy is linked in by link_existing below).
set -uo pipefail
W=$1; ENV=$2; NPAR=${3:-8}; ONLY=${4:-.}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SRC=/user/shadab/sahyadri_mocks/outputs/cutsky_small
A=$W/abacus_all
mkdir -p $A/{mocks,out,wp,logs,tmp,configs,runs}
export PATH=$ENV/bin:$PATH OMP_NUM_THREADS=$(( $(nproc) / NPAR > 0 ? $(nproc) / NPAR : 1 ))
one() {
  local ph=$1 n=ab$1 c=ab$1_g00
  [ -s $A/wp/$c.npz ] && { echo "$n exists"; return; }
  local in=$SRC/BGS_cutsky_AbacusSummit_small_c000_ph${ph}_z0.200_fit8phfsat3_unres_z0.6_r20.2_seed1.parquet
  local reg=$A/tmp/${n}_fullsky.parquet t0=$SECONDS
  {
    nice python $HERE/extract_region.py $in $reg --ra 0 360 --dec -90 90 --zmax 0.4 &&
    nice python $HERE/gama/gama_mocks.py $reg $A/mocks $n 1 --seed $(( $(echo $n | cksum | cut -d' ' -f1) % 100000 )) &&
    rm -f $reg &&
    python $HERE/gama/abacus_config.py $W $c &&
    nice python $HERE/pipeline.py $A/configs/run_$c.yaml --steps prepare,run &&
    nice python $HERE/gama/wp_groups.py $A/out/${c}_groups.parquet $A/wp/$c.npz --nthreads $OMP_NUM_THREADS
  } > $A/logs/$n.log 2>&1
  local rc=$?
  rm -rf $reg $A/runs/$c $A/mocks/$c.parquet
  echo "$n exit $rc $(( SECONDS - t0 ))s"
}
export -f one; export W A HERE SRC
ls $SRC | sed -n 's/^BGS_cutsky_AbacusSummit_small_c000_ph\([0-9]*\)_.*seed1\.parquet$/\1/p' | sort -n |
  grep -vxE '3000|3001|3002|3003|3004|3005|3007|3009|3011|3012' | grep -E "$ONLY" |
  xargs -P $NPAR -I{} bash -c 'one {}'
# the 10 phases with five copies: use copy g00 so every phase contributes one footprint
for ph in 3000 3001 3002 3003 3004 3005 3007 3009 3011 3012; do
  ln -sf $W/wp/ab${ph}_g00.npz $A/wp/ab${ph}_g00.npz
done
echo ALLDONE
