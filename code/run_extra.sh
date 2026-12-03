#!/bin/bash
# resumable runner: each job writes its own CSV; skip jobs whose CSV exists
cd "$(dirname "$0")/.."
run() { out=$1; shift; [ -f "results_extra/$out" ] && return; python3 code/extra_experiments.py "$@" >> results_extra/log_$(echo $out | cut -d. -f1).txt 2>&1; }
LANE=$1
if [ "$LANE" = 1 ]; then
  for r in 0 5 10 15 20 25; do run e1_ablation_B_${r}_$((r+5)).csv e1 B $r $((r+5)); done
  for r in 0 10 20; do run e2_devsize_B4_${r}_$((r+10)).csv e2 B4 $r $((r+10)); done
  for r in 0 15; do run e2_devsize_A4_${r}_$((r+15)).csv e2 A4 $r $((r+15)); done
else
  for r in 0 10 20; do run e4_transfer_${r}_$((r+10)).csv e4 $r $((r+10)); done
  for r in 0 10 20; do run e2_devsize_B3_${r}_$((r+10)).csv e2 B3 $r $((r+10)); done
  for r in 0 15; do run e2_devsize_A2_${r}_$((r+15)).csv e2 A2 $r $((r+15)); done
  run e6_cost_B4.csv e6
fi
echo LANE$LANE DONE
