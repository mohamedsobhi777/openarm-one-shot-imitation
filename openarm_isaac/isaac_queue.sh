#!/usr/bin/env bash
# Simulator queue, one Isaac process at a time (the simulator and a local training job together exhaust the RAM).
# 1. sorting datasets (render-only) so the sorting model can train elsewhere while the closed loop runs;
# 2. closed-loop relational evaluation, headline pass: informative demo + paired object switch, N episodes;
# 3. sorting physics check with the 3-copy pool (the expert ceiling for closed-loop sorting);
# 4. closed-loop relational controls: no demo, final image only, wrong demo, paired relation switch, N/2 episodes.
# Usage: openarm_isaac/isaac_queue.sh <relational checkpoint> [N=100]
set -u
cd "$(dirname "$0")/.."
R=openarm_isaac/run_isaac.sh; CK=$1; N=${2:-100}; RD=$(dirname "$CK")
filt() { grep -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" ; }
for spec in "sort_val 150 2" "sort_test 150 3" "sort_train 1500 1"; do
  set -- $spec
  $R openarm_isaac/scripts/gen_sort_dataset.py openarm_isaac/data/$1 $2 $3 --cont 2>&1 | filt > openarm_isaac/data/gen_$1.log
  echo "$(date +%H:%M) $1: $(grep -a 'pairs in' openarm_isaac/data/gen_$1.log | tail -1)"
done
$R openarm_isaac/scripts/eval_policy.py "$CK" "$N" 100 --modes informative,switch_obj --out "$RD/eval_main_seed100.json" 2>&1 | filt > "$RD/eval_main_seed100.log"
echo "$(date +%H:%M) closed loop (informative, switch_obj): $(grep -a SUMMARY "$RD/eval_main_seed100.log" | cut -c1-600)"
$R openarm_isaac/scripts/sort_check.py 12 0 2>&1 | filt > openarm_isaac/out/sort_check_seed0_v4.log
echo "$(date +%H:%M) sort_check: $(grep -a '^success' openarm_isaac/out/sort_check_seed0_v4.log)"
$R openarm_isaac/scripts/eval_policy.py "$CK" $((N / 2)) 200 --modes no_demo,final_only,wrong_demo,switch --out "$RD/eval_controls_seed200.json" 2>&1 | filt > "$RD/eval_controls_seed200.log"
echo "$(date +%H:%M) closed loop (controls): $(grep -a SUMMARY "$RD/eval_controls_seed200.log" | cut -c1-600)"
echo ISAAC_QUEUE_DONE
