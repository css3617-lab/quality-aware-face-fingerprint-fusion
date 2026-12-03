#!/bin/bash
cd "$(dirname "$0")/.."
run() { out=$1; shift; [ -f "results_extra/$out" ] && return; python3 code/revision_experiments.py "$@" >> results_extra/log_rev_$2_$3.txt 2>&1; }
if [ "$1" = 1 ]; then
  for r in 0 5 10; do run e8_qbaselines_B_${r}_$((r+5)).csv B $r $((r+5)); done
  run e8_qbaselines_A_0_15.csv A 0 15
else
  for r in 15 20 25; do run e8_qbaselines_B_${r}_$((r+5)).csv B $r $((r+5)); done
  run e8_qbaselines_A_15_30.csv A 15 30
fi
echo LANE$1 DONE
