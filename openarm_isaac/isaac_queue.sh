#!/usr/bin/env bash
# Simulator queue, one Isaac process at a time (the simulator and a local training job together exhaust the RAM):
# sorting physics check with the 3-copy pool, sorting datasets, closed-loop relational evaluation of a checkpoint.
# Usage: openarm_isaac/isaac_queue.sh <relational checkpoint> [episodes]
set -u
cd "$(dirname "$0")/.."
R=openarm_isaac/run_isaac.sh; CK=$1; N=${2:-100}
filt() { grep -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" ; }
$R openarm_isaac/scripts/sort_check.py 12 0 2>&1 | filt > openarm_isaac/out/sort_check_seed0_v4.log
echo "sort_check: $(grep -a '^success' openarm_isaac/out/sort_check_seed0_v4.log)"
for spec in "sort_train 1500 1" "sort_val 150 2" "sort_test 150 3"; do
  set -- $spec
  $R openarm_isaac/scripts/gen_sort_dataset.py openarm_isaac/data/$1 $2 $3 --cont 2>&1 | filt > openarm_isaac/data/gen_$1.log
  echo "$1: $(tail -1 openarm_isaac/data/gen_$1.log)"
done
$R openarm_isaac/scripts/eval_policy.py "$CK" "$N" 100 2>&1 | filt > "$(dirname "$CK")/eval_seed100.log"
echo "closed loop: $(grep -a SUMMARY "$(dirname "$CK")/eval_seed100.log" | cut -c1-400)"
echo ISAAC_QUEUE_DONE
