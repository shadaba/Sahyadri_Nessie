#!/bin/bash
# GAMA comparison runs: train the four GAMA-depth models, then group every GAMA-like mock copy and
# GAMA itself.   bash run_gama.sh WORK ENV_PREFIX NPAR [train|run|all] [CONFIG_REGEX]
set -uo pipefail
W=$1; ENV=$2; NPAR=$3; WHAT=${4:-all}; ONLY=${5:-.}
HERE=$(cd "$(dirname "$0")/.." && pwd)
export PATH=$ENV/bin:$PATH
mkdir -p $W/logs
python $HERE/gama/gama_configs.py $W
one() {
  local c=$1 name=$(basename $1 .yaml) steps=$2
  /usr/bin/time -v nice python $HERE/pipeline.py $c --steps $steps > $W/logs/$name.log 2>&1
  echo "$name exit $? $(grep -h 'Maximum resident' $W/logs/$name.log | awk '{print $6/1e6 " GB"}' | tr '\n' ' ')"
}
export -f one; export W HERE
if [ "$WHAT" != run ]; then
  for c in $W/configs/train_*.yaml; do one $c prepare,calibrate,train,run & done; wait
fi
if [ "$WHAT" != train ]; then
  ls $W/configs/run_*.yaml | grep -E "run_($ONLY)" | xargs -P $NPAR -I{} bash -c 'one {} prepare,run'
fi
echo ALLDONE
