#!/bin/bash
# pawna: gravitational-redshift forecast at a DESI-BGS magnitude limit.
#   bash bgs_run.sh W RMAX ENV_PREFIX [NAB=300] [NPAR=10] [STEPS=abtrain,train,sah,ab,summary]
# W/mocks must already hold the Sahyadri copies, train patches and n(z), and W/phi their potentials
# (bgs_sahyadri.sh on leap, then rsync). Steps:
#   abtrain  ab3000/ab3001 training patches at RMAX (truth from the halo cut-skies)
#   train    T_r3, T_r4, T_ab3000 at RMAX (bgs_configs.py; pipeline prepare,calibrate,train,run)
#   sah      group the 60 Sahyadri copies, then gravz_xi.py with the potentials -> W/gravz/xi/
#   ab       NAB Abacus phases (3000, 3001 excluded): extract -> one GAMA copy at RMAX -> group (T_ab3000,
#            truth off) -> gravz_xi.py -> W/gravz/xi_abacus/; mock copy, run dir and members deleted
#   summary  gravz_summary.py W  (no GAMA at this depth)
set -uo pipefail
W=$1; RMAX=$2; ENV=$3; NAB=${4:-300}; NPAR=${5:-10}; STEPS=${6:-abtrain,train,sah,ab,summary}
HERE=$(cd "$(dirname "$0")/../.." && pwd)          # .../validation
SRC=/user/shadab/sahyadri_mocks/outputs
export PATH=$ENV/bin:$PATH
mkdir -p $W/{mocks,logs,gravz/xi,gravz/xi_abacus,abacus/{mocks,out,tmp,logs}}
has() { [[ ",$STEPS," == *",$1,"* ]]; }
seed() { echo $(( $(echo $1 | cksum | cut -d' ' -f1) % 100000 )); }
export -f seed; export W RMAX HERE SRC

if has abtrain; then
  for ph in 3000 3001; do (
    tag=AbacusSummit_small_c000_ph${ph}_z0.200_fit8phfsat3_unres_z0.6_r20.2; reg=$W/abacus/tmp/ab${ph}_fullsky.parquet
    [ -s $W/mocks/ab${ph}_train.parquet ] && exit 0
    nice python $HERE/extract_region.py $SRC/cutsky_small/BGS_cutsky_${tag}_seed1.parquet $reg --ra 0 360 --dec -90 90 \
      --zmax 0.4 --halo-cutsky $SRC/halo_cutsky_small/HALO_cutsky_${tag}_m0.3_seed1.parquet --delta-mean 77.12528578648457 &&
    nice python $HERE/gama/gama_mocks.py $reg $W/mocks ab$ph 1 --train --rmax $RMAX --seed $(seed ab$ph)
    echo "abtrain ab$ph exit $?"; rm -f $reg ) > $W/logs/abtrain_$ph.log 2>&1 &
  done; wait; tail -qn1 $W/logs/abtrain_*.log
fi
python $HERE/gama/gravz/bgs_configs.py $W
if has train; then
  export OMP_NUM_THREADS=$(( $(nproc) / 3 ))
  for c in $W/configs/train_*.yaml; do
    ( /usr/bin/time -v nice python $HERE/pipeline.py $c --steps prepare,calibrate,train,run > $W/logs/$(basename $c .yaml).log 2>&1
      echo "$(basename $c .yaml) exit $?" ) &
  done; wait
fi
if has sah; then
  export OMP_NUM_THREADS=$(( $(nproc) / NPAR > 0 ? $(nproc) / NPAR : 1 ))
  ls $W/configs/run_r*.yaml | xargs -P $NPAR -I{} bash -c '
    c={}; n=$(basename $c .yaml); n=${n#run_}; m=${n%_g??}
    [ -s $W/gravz/xi/$n.npz ] && exit 0
    { nice python $HERE/pipeline.py $c --steps prepare,run &&
      nice python $HERE/gama/gravz/gravz_xi.py $W/out/mocks/$m/${n}_groups.parquet $W/gravz/xi/$n.npz --phi $W/phi/${n}_phi.npz
    } > $W/logs/sah_$n.log 2>&1; echo "sah $n exit $?"; rm -rf $W/runs/$n'
fi
if has ab; then
  export OMP_NUM_THREADS=$(( $(nproc) / NPAR > 0 ? $(nproc) / NPAR : 1 ))
  ls $SRC/cutsky_small | sed -n 's/^BGS_cutsky_AbacusSummit_small_c000_ph\([0-9]*\)_.*seed1\.parquet$/\1/p' | sort -n |
    grep -vxE '3000|3001' | head -n $NAB | xargs -P $NPAR -I{} bash -c '
    ph={}; n=ab$ph; c=${n}_g00; A=$W/abacus; t0=$SECONDS
    [ -s $W/gravz/xi_abacus/$c.npz ] && exit 0
    reg=$A/tmp/${n}_fullsky.parquet
    { nice python $HERE/extract_region.py $SRC/cutsky_small/BGS_cutsky_AbacusSummit_small_c000_ph${ph}_z0.200_fit8phfsat3_unres_z0.6_r20.2_seed1.parquet \
          $reg --ra 0 360 --dec -90 90 --zmax 0.4 &&
      nice python $HERE/gama/gama_mocks.py $reg $A/mocks $n 1 --rmax $RMAX --seed $(seed $n) && rm -f $reg &&
      python $HERE/gama/gravz/bgs_configs.py $W $n &&
      nice python $HERE/pipeline.py $W/configs/run_$c.yaml --steps prepare,run &&
      nice python $HERE/gama/gravz/gravz_xi.py $A/out/${c}_groups.parquet $W/gravz/xi_abacus/$c.npz
    } > $A/logs/$n.log 2>&1
    rc=$?; rm -rf $reg $W/runs/$c $A/mocks/$c.parquet $A/out/${c}_members.parquet
    echo "ab $n exit $rc $(( SECONDS - t0 ))s"'
fi
if has summary; then
  python $HERE/gama/gravz/gravz_summary.py $W
fi
echo BGSDONE
