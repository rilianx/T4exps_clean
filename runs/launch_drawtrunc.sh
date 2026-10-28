#!/usr/bin/env bash
# Truncado del posterior (draw_depth_ratio): calibracion vs costo.
# El motor evalua libremente; solo se limita a que le cree el modelo.
#   launch_drawtrunc.sh "<ratios>" "<ordenes>" [paralelismo]
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
RATIOS=${1:-2,4}; ORD=${2:-1-16}; PAR=${3:-7}
run_one() { r=$1; o=$2; tag=dt${r}_o${o}_c0.98
  [ -f runs/stage3_${tag}_result.json ] && return 0
  $PY runs/replay.py --tag $tag --impute --estimator paired --impact-on auto \
     --draw-depth-ratio $r --confidence 0.98 --tolerance 0.0116 \
     --seed $((100+o)) --order-seed $o --timeout 300 --oracle runs/oracle_extended.csv \
     --allow-solver --jobs 2 > runs/stage3_${tag}.log 2>&1; }
export -f run_one; export PY
lo=${ORD%-*}; hi=${ORD#*-}
echo "[$(date +%T)] draw-trunc: ratios $RATIOS, ordenes $ORD, -P $PAR"
( for r in ${RATIOS//,/ }; do for o in $(seq $lo $hi); do echo "$r $o"; done; done ) | xargs -P $PAR -n 2 bash -c 'run_one "$0" "$1"'
echo "[$(date +%T)] agregando"
for r in ${RATIOS//,/ }; do ./runs/aggregate_calib.py dt${r} --orders $ORD --levels 0.98 --json runs/calibration_dt${r}.json; done
echo "--- baseline sin truncar ---"; ./runs/aggregate_calib.py calauto --orders $ORD --levels 0.98
./runs/build_oracle.py | head -1; echo "[$(date +%T)] DRAWTRUNC COMPLETO"
