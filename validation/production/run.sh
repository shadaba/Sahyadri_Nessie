#!/bin/bash
# Run release v1.0 for one family: train the two models, then every full-sky mock.
#   bash run.sh FAMILY WORK ENV_PREFIX NPAR [NZDIR] [train|run|all] [MOCK_REGEX]
# Logs (with peak memory) in WORK/logs; catalogues in WORK/release/v1.0/FAMILY/<mock>/.
set -uo pipefail
FAM=$1; W=$2; ENV=$3; NPAR=$4; NZ=${5:-}; WHAT=${6:-all}; ONLY=${7:-.}
HERE=$(cd "$(dirname "$0")/.." && pwd)
export PATH=$ENV/bin:$PATH
mkdir -p $W/logs
python $HERE/production/make_configs.py $FAM $W $NZ
one() {  # config name
  local c=$1 name=$(basename $1 .yaml) steps=$2
  /usr/bin/time -v nice python $HERE/pipeline.py $c --steps $steps > $W/logs/$name.log 2>&1
  echo "$name exit $? $(grep -h 'Maximum resident' $W/logs/$name.log | awk '{print $6/1e6 " GB"}' | tr '\n' ' ')"
}
export -f one; export W HERE
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(( $(nproc) / NPAR > 0 ? $(nproc) / NPAR : 1 ))}   # avoid OpenMP oversubscription
if [ "$WHAT" != run ]; then
  for c in $W/configs/train_*.yaml; do one $c prepare,calibrate,train,run & done; wait
fi
if [ "$WHAT" != train ]; then
  ls $W/configs/run_*.yaml | grep -E "run_($ONLY)" | xargs -P $NPAR -I{} bash -c 'one {} prepare,run'
fi
echo ALLDONE
