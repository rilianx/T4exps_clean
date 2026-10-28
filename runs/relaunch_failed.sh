#!/usr/bin/env bash
# Relanza las replicas que murieron por TimeoutExpired (B2) bajo sobresuscripcion.
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
todo=""
for o in $(seq 1 16); do
  for c in 0.9 0.95; do
    r=runs/stage3_lvl${c}_o${o}_result.json
    [ -f "$r" ] || todo="$todo lvl:$c:$o"
  done
  r=runs/stage3_lucb_o${o}_c0.98_result.json; l=runs/stage3_lucb_o${o}_c0.98.log
  [ -f "$l" ] && [ ! -f "$r" ] && todo="$todo lucb::$o"
done
echo "[$(date +%T)] a relanzar:$todo"
run_one() { IFS=: read kind c o <<< "$1"
  if [ "$kind" = lvl ]; then tag=lvl${c}_o${o}; extra="--confidence $c"
  else tag=lucb_o${o}_c0.98; extra="--confidence 0.98 --selection lucb"; fi
  rm -f runs/stage3_${tag}_evals.csv
  $PY runs/replay.py --tag $tag --impute --estimator paired --impact-on auto $extra \
     --tolerance 0.0116 --seed $((100+o)) --order-seed $o --timeout 300 \
     --oracle runs/oracle_extended.csv --allow-solver --jobs 2 > runs/stage3_${tag}.log 2>&1; }
export -f run_one; export PY
echo $todo | tr ' ' '\n' | grep . | xargs -P 5 -n 1 bash -c 'run_one "$0"'
echo "[$(date +%T)] RELANZADOS COMPLETOS"
