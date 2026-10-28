#!/usr/bin/env bash
# Replicas para el diagrama de confiabilidad: varios umbrales, ordenes aleatorios.
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
LEV=${1:-0.9,0.95}; ORD=${2:-1-16}; PAR=${3:-6}
run_one() { c=$1; o=$2; tag=lvl${c}_o${o}
  [ -f runs/stage3_${tag}_result.json ] && return 0
  $PY runs/replay.py --tag $tag --impute --estimator paired --impact-on auto \
     --confidence $c --tolerance 0.0116 --seed $((100+o)) --order-seed $o \
     --timeout 300 --oracle runs/oracle_extended.csv --allow-solver --jobs 2 > runs/stage3_${tag}.log 2>&1; }
export -f run_one; export PY
lo=${ORD%-*}; hi=${ORD#*-}
echo "[$(date +%T)] niveles $LEV, ordenes $ORD, -P $PAR"
( for c in ${LEV//,/ }; do for o in $(seq $lo $hi); do echo "$c $o"; done; done ) | xargs -P $PAR -n 2 bash -c 'run_one "$0" "$1"'
echo "[$(date +%T)] NIVELES COMPLETOS"
