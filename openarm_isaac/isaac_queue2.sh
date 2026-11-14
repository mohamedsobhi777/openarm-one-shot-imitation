#!/usr/bin/env bash
# Second simulator queue, one Isaac process at a time:
# 1. closed-loop sorting, headline pass: informative demo + scripted decisions (the executor's ceiling), N episodes;
# 2. closed-loop sorting controls: no demo, final image only, demo of another rule, NC episodes;
# 3. closed-loop relational, informative demo, 100 episodes per extra relational checkpoint (seed variance);
# 4. relation switch rerun for the main checkpoint (SWITCH_CK) with the fixed second-relation sampler, 50 pairs.
# Usage: openarm_isaac/isaac_queue2.sh <sorting checkpoint> [N=50] [NC=30] [relational checkpoints...]
set -u
cd "$(dirname "$0")/.."
R=openarm_isaac/run_isaac.sh; CK=$1; N=${2:-50}; NC=${3:-30}; shift 3 || shift $#; RD=$(dirname "$CK")
filt() { grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" ; }
$R openarm_isaac/scripts/eval_sort.py "$CK" "$N" 100 --modes informative,scripted --out "$RD/eval_sort_main_seed100.json" 2>&1 | filt > "$RD/eval_sort_main_seed100.log"
echo "$(date +%H:%M) sorting (informative, scripted): $(grep -a SUMMARY "$RD/eval_sort_main_seed100.log" | cut -c1-700)"
$R openarm_isaac/scripts/eval_sort.py "$CK" "$NC" 200 --modes no_demo,final_only,wrong_demo --out "$RD/eval_sort_controls_seed200.json" 2>&1 | filt > "$RD/eval_sort_controls_seed200.log"
echo "$(date +%H:%M) sorting (controls): $(grep -a SUMMARY "$RD/eval_sort_controls_seed200.log" | cut -c1-700)"
for rck in "$@"; do
  [ -f "$rck" ] || { echo "missing $rck"; continue; }
  rd=$(dirname "$rck")
  $R openarm_isaac/scripts/eval_policy.py "$rck" 100 100 --modes informative --out "$rd/eval_main_seed100.json" 2>&1 | filt > "$rd/eval_main_seed100.log"
  echo "$(date +%H:%M) relational $(basename "$rd") informative: $(grep -a SUMMARY "$rd/eval_main_seed100.log" | cut -c1-500)"
done
SCK=${SWITCH_CK:-openarm_isaac/runs/gate_m1_ptr_s0/best.pt}; SD=$(dirname "$SCK")
$R openarm_isaac/scripts/eval_policy.py "$SCK" 50 400 --modes switch --out "$SD/eval_switch_seed400.json" 2>&1 | filt > "$SD/eval_switch_seed400.log"
echo "$(date +%H:%M) relation switch rerun: $(grep -a SUMMARY "$SD/eval_switch_seed400.log" | cut -c1-500)"
echo ISAAC_QUEUE2_DONE
