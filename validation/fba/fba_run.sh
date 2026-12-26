#!/bin/bash
# pawna: group finding on the DESI DR1 fibre-assigned mocks.
#   bash fba_run.sh W ENV_PREFIX [K=0] [NPAR=8] [STEPS=pull,abregion,train,run,summary] [KM=K] [VARIANTS=all]
# Sample tag from the environment: TAG (e.g. -bf; default empty = BGS BRIGHT in the test box) and BOX
# (extract_region.py box arguments for the Abacus regions)
#   pull      rsync W/fba and W/regions from leap (made there by fba_leap.sh)
#   abregion  Abacus region files with M200b from the halo cut-skies and the fibre assignment;
#             n(z) at r < 19.5 for ab3002
#   nzbf      n(z) files of the BRIGHT + FAINT target sample (fba_nz_bf.py)
#   setk      W/regions/<m>_k<K>.parquet from the k0 files (fba_setk.py), for K != 0
#   train     step 3: mass calibration + ML on fibre-assigned mocks (fba_configs.py)
#   run       every mock x variant (full, obs, nnz, hybrid; *_rt with the retrained models)
#   summary   fba_summary.py -> W/summary_k<K>.csv
set -uo pipefail
W=$1; ENV=$2; K=${3:-0}; NPAR=${4:-8}; STEPS=${5:-pull,abregion,train,run,summary}; KM=${6:-$K}; VARS=${7:-}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SRC=/user/shadab/sahyadri_mocks/outputs
LEAP=shadab@leap.theory.tifr.res.in:/user1/shadab/sahyadri_nessie/fba
BOX=${BOX:-"--ra 310 360 --dec -10 14 --zmax 0.4"}; TAG=${TAG:-}
export PATH=$ENV/bin:$PATH
mkdir -p $W/{fba,regions,nz,logs,runs,train}
has() { [[ ",$STEPS," == *",$1,"* ]]; }
export W HERE K TAG

if has pull; then rsync -a $LEAP/fba/ $W/fba/ && rsync -a $LEAP/regions/ $W/regions/ || exit 1; fi
if has abregion; then
  for ph in 3000 3001 3002; do (
    tag=AbacusSummit_small_c000_ph${ph}_z0.200_fit8phfsat3_unres_z0.6_r20.2
    [ -s $W/regions/ab${ph}${TAG}_k$K.parquet ] || nice python $HERE/extract_region.py $SRC/cutsky_small/BGS_cutsky_${tag}_seed1.parquet \
      $W/regions/ab${ph}${TAG}_k$K.parquet $BOX --halo-cutsky $SRC/halo_cutsky_small/HALO_cutsky_${tag}_m0.3_seed1.parquet \
      --delta-mean 77.12528578648457 --fba $W/fba/ab${ph}${TAG}_fba.parquet --fba-k $K
    echo "abregion ab$ph exit $?" ) > $W/logs/abregion_$ph$TAG.log 2>&1 &
  done
  [ -s $W/nz/ab3002_nz.csv ] || python $HERE/make_nz.py \
    $SRC/cutsky_small/BGS_cutsky_AbacusSummit_small_c000_ph3002_z0.200_fit8phfsat3_unres_z0.6_r20.2_seed1.parquet \
    $W/nz/ab3002_nz.csv --rmax 19.5
  wait; tail -qn1 $W/logs/abregion_*$TAG.log
fi
if has setk; then
  for f in $W/regions/*${TAG}_k0.parquet; do o=${f%_k0.parquet}_k$K.parquet; [ -s $o ] || python $HERE/fba/fba_setk.py $f $o $K; done
fi
TAG=$TAG python $HERE/fba/fba_configs.py $W $K $KM $VARS
if has nzbf; then    # n(z) of BRIGHT + FAINT(+HIP) targets: n(r<19.5) + 0.695 [n(r<20.175) - n(r<19.5)]
  [ -s $W/nz/ab3002_r20.175_nz.csv ] || python $HERE/make_nz.py \
    $SRC/cutsky_small/BGS_cutsky_AbacusSummit_small_c000_ph3002_z0.200_fit8phfsat3_unres_z0.6_r20.2_seed1.parquet \
    $W/nz/ab3002_r20.175_nz.csv --rmax 20.175
  python $HERE/fba/fba_nz_bf.py $W
fi
if has train; then
  export OMP_NUM_THREADS=$(( $(nproc) / NPAR > 0 ? $(nproc) / NPAR : 1 ))
  ls $W/configs/train${TAG}_k${K}_*.yaml | xargs -P $NPAR -I{} bash -c '
    c={}; n=$(basename $c .yaml)
    [ -s $W/train/k$K/T_fba${TAG}_${n#train${TAG}_k${K}_}/ml_model.joblib ] && exit 0
    nice python $HERE/pipeline.py $c --steps prepare,calibrate,train,run > $W/logs/$n.log 2>&1; echo "$n exit $?"'
fi
if has run; then
  export OMP_NUM_THREADS=$(( $(nproc) / NPAR > 0 ? $(nproc) / NPAR : 1 ))
  ls $W/configs/run_*_k${K}_*.yaml | { if [ -z "$TAG" ]; then grep -v -- "-[a-z0-9]*_k${K}_"; else grep -- "${TAG}_k${K}_"; fi; } | xargs -P $NPAR -I{} bash -c '
    c={}; n=$(basename $c .yaml); n=${n#run_}
    [ -s $W/runs/$n/target_scores.log ] && exit 0
    nice python $HERE/pipeline.py $c --steps prepare,run > $W/logs/run_$n.log 2>&1; echo "run $n exit $?"
    rm -f $W/runs/$n/*_grouptable_* $W/runs/$n/*_halotable_*'
fi
if has summary; then python $HERE/fba/fba_summary.py $W $K; fi
echo FBADONE
