#!/usr/bin/env bash
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
ORD=${1:-1-8}; PAR=${2:-4}
run_one() { o=$1; tag=lucb_o${o}_c0.98
  [ -f runs/stage3_${tag}_result.json ] && return 0
  $PY runs/replay.py --tag $tag --impute --estimator paired --impact-on auto --selection lucb \
     --confidence 0.98 --tolerance 0.0116 --seed $((100+o)) --order-seed $o \
     --timeout 300 --oracle runs/oracle_extended.csv --allow-solver --jobs 2 > runs/stage3_${tag}.log 2>&1; }
export -f run_one; export PY
lo=${ORD%-*}; hi=${ORD#*-}
echo "[$(date +%T)] LUCB ordenes $ORD -P $PAR"
seq $lo $hi | xargs -P $PAR -n 1 bash -c 'run_one "$0"'
echo "[$(date +%T)] agregando"; ./runs/aggregate_calib.py lucb --orders $ORD --levels 0.98 --json runs/calibration_lucb.json
./runs/build_oracle.py | head -1; echo "[$(date +%T)] LUCB COMPLETO"
