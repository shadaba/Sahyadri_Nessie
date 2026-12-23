#!/bin/bash
# Mass-weighted environment wp of the selected groups (wp_massw.py) on GAMA, the 110 GAMA-footprint mock
# copies and one copy of every AbacusSummit phase, then the covariance files and figures.
#   bash run_wp_massw.sh WORK ENV_PREFIX [ZMIN] [TAG] [NPAR]        defaults 0.05 _mw_z05 4
# Writes WORK/wp$TAG (GAMA + copies), WORK/abacus_all/wp$TAG (phases; the 10 phases of the 5-copy set are
# linked from WORK/wp$TAG), WORK/abacus_all/plots/cov_sel_massw*.npz and WORK/mass_env/plots_massw/.
set -u
W=$1; PY=$2/bin/python; ZMIN=${3:-0.05}; TAG=${4:-_mw_z05}; NPAR=${5:-4}
R=$(cd "$(dirname "$0")" && pwd)
NTH=$(( $(nproc) / NPAR ))
export OMP_NUM_THREADS=$NTH PY R ZMIN NTH
mkdir -p $W/wp$TAG/logs $W/abacus_all/wp$TAG/logs

job() {   # groups_file out_npz
    [ -s "$2" ] && { echo "$(basename $2) exists"; return; }
    nice $PY $R/wp_massw.py "$1" "$2" --zmin $ZMIN --nthreads $NTH > "$(dirname $2)/logs/$(basename $2 .npz).log" 2>&1
    echo "$(basename $2) exit $?"
}
export -f job
{
  for f in $W/out/gama/*_groups.parquet $W/out/mocks/*/*_g??_groups.parquet; do
      echo "$f $W/wp$TAG/$(basename $f _groups.parquet).npz"
  done
  for f in $W/abacus_all/out/ab*_g00_groups.parquet; do
      echo "$f $W/abacus_all/wp$TAG/$(basename $f _groups.parquet).npz"
  done
} | xargs -P $NPAR -L 1 bash -c 'job "$@"' _
for f in $W/wp$TAG/ab30[01]?_g00.npz; do ln -sf $f $W/abacus_all/wp$TAG/; done
cd $R
$PY make_cov_massw.py $W $TAG && echo "make_cov_massw exit $?"
echo ALLDONE
