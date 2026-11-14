#!/usr/bin/env bash
# Simulator queue in two parallel streams (two Isaac processes fit in RAM and VRAM; replaces the tail of
# isaac_queue2.sh, which ran everything in sequence).
#   stream a: wait for a running relational eval (if any) -> closed-loop relational for the checkpoints given
#             (informative demo, N_REL episodes each) -> sorting controls (no demo, final image only, demo of another
#             rule; N_CTRL episodes) once the sorting checkpoint's offline test evaluation exists;
#   stream b: relation switch rerun for SWITCH_CK (fixed second-relation sampler, 50 pairs) -> sorting headline pass
#             (informative demo + scripted decisions, N_SORT episodes) once the sorting evaluation exists.
# Usage: openarm_isaac/isaac_queue3.sh a|b <sorting checkpoint> [relational checkpoints...]
#        (env: N_REL=50 N_SORT=50 N_CTRL=30 SWITCH_CK=openarm_isaac/runs/gate_m1_ptr_s0/best.pt)
set -u
cd "$(dirname "$0")/.."
R=openarm_isaac/run_isaac.sh; STREAM=$1; SCK=$2; shift 2; SRD=$(dirname "$SCK")
N_REL=${N_REL:-50}; N_SORT=${N_SORT:-50}; N_CTRL=${N_CTRL:-30}; SWITCH_CK=${SWITCH_CK:-openarm_isaac/runs/gate_m1_ptr_s0/best.pt}
filt() { grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" ; }
summ() { grep -a SUMMARY "$1" | cut -c1-700; }
wait_sort() { until [ -f "$SRD/eval_test.json" ]; do sleep 60; done; }

if [ "$STREAM" = a ]; then
  while pgrep -f "eval_policy[.]py .*--modes informative" >/dev/null; do sleep 30; done
  for rck in "$@"; do
    [ -f "$rck" ] || { echo "missing $rck"; continue; }
    rd=$(dirname "$rck")
    $R openarm_isaac/scripts/eval_policy.py "$rck" "$N_REL" 100 --modes informative --out "$rd/eval_main_seed100.json" 2>&1 | filt > "$rd/eval_main_seed100.log"
    echo "$(date +%H:%M) relational $(basename "$rd") informative: $(summ "$rd/eval_main_seed100.log")"
  done
  wait_sort
  $R openarm_isaac/scripts/eval_sort.py "$SCK" "$N_CTRL" 200 --modes no_demo,final_only,wrong_demo --out "$SRD/eval_sort_controls_seed200.json" 2>&1 | filt > "$SRD/eval_sort_controls_seed200.log"
  echo "$(date +%H:%M) sorting (controls): $(summ "$SRD/eval_sort_controls_seed200.log")"
  echo ISAAC_QUEUE3_A_DONE
else
  d=$(dirname "$SWITCH_CK")
  $R openarm_isaac/scripts/eval_policy.py "$SWITCH_CK" 50 400 --modes switch --out "$d/eval_switch_seed400.json" 2>&1 | filt > "$d/eval_switch_seed400.log"
  echo "$(date +%H:%M) relation switch rerun: $(summ "$d/eval_switch_seed400.log")"
  wait_sort
  $R openarm_isaac/scripts/eval_sort.py "$SCK" "$N_SORT" 100 --modes informative,scripted --out "$SRD/eval_sort_main_seed100.json" 2>&1 | filt > "$SRD/eval_sort_main_seed100.log"
  echo "$(date +%H:%M) sorting (informative, scripted): $(summ "$SRD/eval_sort_main_seed100.log")"
  echo ISAAC_QUEUE3_B_DONE
fi
