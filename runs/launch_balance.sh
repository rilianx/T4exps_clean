#!/usr/bin/env bash
# Cota al desbalance de profundidad: calibracion vs costo.
#   launch_balance.sh "<ratios>" "<ordenes>" [paralelismo]
# ratio "none" = sin cota (baseline 0.3, ya medido como 13/16).
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
RATIOS=${1:-2,4}; ORD=${2:-1-16}; PAR=${3:-8}
run_one() { r=$1; o=$2; tag=bal${r}_o${o}_c0.98
  [ -f runs/stage3_${tag}_result.json ] && return 0
  extra=""; [ "$r" != "none" ] && extra="--max-depth-ratio $r"
  $PY runs/replay.py --tag $tag --impute --estimator paired --impact-on auto $extra \
     --confidence 0.98 --tolerance 0.0116 --seed $((100+o)) --order-seed $o \
     --oracle runs/oracle_extended.csv --allow-solver --jobs 2 > runs/stage3_${tag}.log 2>&1; }
export -f run_one; export PY
lo=${ORD%-*}; hi=${ORD#*-}
echo "[$(date +%T)] balance: ratios $RATIOS, ordenes $ORD, -P $PAR"
( for r in ${RATIOS//,/ }; do for o in $(seq $lo $hi); do echo "$r $o"; done; done ) | xargs -P $PAR -n 2 bash -c 'run_one "$0" "$1"'
echo "[$(date +%T)] agregando"
for r in ${RATIOS//,/ }; do ./runs/aggregate_calib.py bal${r} --orders $ORD --levels 0.98 --json runs/calibration_bal${r}.json; done
echo "--- baseline sin cota (calauto) ---"; ./runs/aggregate_calib.py calauto --orders $ORD --levels 0.98
./runs/build_oracle.py | head -1; echo "[$(date +%T)] BALANCE COMPLETO"
