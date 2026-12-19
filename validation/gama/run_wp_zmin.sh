#!/bin/bash
# Group-galaxy wp with a different zmin, on everything measured before:
#   GAMA + the 112 GAMA-footprint catalogues (wp and jackknife) and one copy of all 1298 AbacusSummit phases.
#   bash run_wp_zmin.sh WORK ENV_PREFIX ZMIN TAG [NPAR]      e.g.  ... 0.05 _z05 4
# Writes WORK/wp$TAG, WORK/wpjk$TAG, WORK/abacus_all/wp$TAG and their plots; skips files that exist.
set -u
W=$1; PY=$2/bin/python; ZMIN=$3; TAG=$4; NPAR=${5:-4}
R=$(cd "$(dirname "$0")" && pwd)
NTH=$(( $(nproc) / NPAR ))
export OMP_NUM_THREADS=$NTH PY R W ZMIN NTH
mkdir -p $W/wp$TAG/logs $W/wpjk$TAG/logs $W/abacus_all/wp$TAG/logs

job() {   # kind groups_file out_npz
    [ -s "$3" ] && { echo "$(basename $3) exists"; return; }
    local s=wp_groups.py; [ "$1" = jk ] && s=wp_jk.py
    nice $PY $R/$s "$2" "$3" --zmin $ZMIN --nthreads $NTH > "$(dirname $3)/logs/$(basename $3 .npz).log" 2>&1
    echo "$(basename $3) $1 exit $?"
}
export -f job

{
  for f in $W/out/gama/*_groups.parquet $W/out/mocks/*/*_groups.parquet; do
      n=$(basename $f _groups.parquet)
      echo "wp $f $W/wp$TAG/$n.npz"; echo "jk $f $W/wpjk$TAG/$n.npz"
  done
  for f in $W/abacus_all/out/ab*_g00_groups.parquet; do
      n=$(basename $f _groups.parquet)
      echo "wp $f $W/abacus_all/wp$TAG/$n.npz"
  done
} | xargs -P $NPAR -L 1 bash -c 'job "$@"' _

# phases 3000-3012: their g00 copy is one of the 112 catalogues above
for f in $W/wp$TAG/ab30[01][0-9]_g00.npz; do ln -sf $f $W/abacus_all/wp$TAG/; done

$PY $R/plot_wp.py $W/wp$TAG $W/wp$TAG/plots $W > $W/wp$TAG/plots.log 2>&1; echo "plot_wp exit $?"
$PY $R/compare_cov.py $W/wpjk$TAG $W/wpjk$TAG/plots > $W/wpjk$TAG/plots.log 2>&1; echo "compare_cov exit $?"
$PY $R/cov_abacus_all.py $W $W/abacus_all/plots$TAG $TAG > $W/abacus_all/cov$TAG.log 2>&1; echo "cov_abacus_all exit $?"
# named copy next to the zmin=0.02 covariance
cp -p $W/abacus_all/plots$TAG/cov_abacus_all.npz $W/abacus_all/plots/cov_abacus_all$TAG.npz
cp -p $W/abacus_all/plots$TAG/summary_cov_all.json $W/abacus_all/plots/summary_cov_all$TAG.json
for f in sigma corr chi2 rich; do cp -p $W/abacus_all/plots$TAG/fig_cov_all_$f.png $W/abacus_all/plots/fig_cov_all_${f}$TAG.png; done
$PY $R/make_cov_files.py $W $TAG; echo "make_cov_files exit $?"
echo ALLDONE
