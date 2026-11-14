#!/usr/bin/env bash
# Second simulator queue, one Isaac process at a time:
# 1. closed-loop relational, informative demo, N_REL episodes per extra relational checkpoint (seed variance);
# 2. closed-loop sorting with the sorting checkpoint, once its offline test evaluation exists (eval_test.json next to
#    it, i.e. training is finished and synced): informative demo + scripted decisions (the executor's ceiling) for
#    N_SORT episodes, then no demo / final image only / demo of another rule for N_CTRL episodes;
# 3. relation switch rerun for the main relational checkpoint (SWITCH_CK) with the fixed second-relation sampler,
#    50 pairs. If the sorting checkpoint is not ready after step 1, step 3 runs first.
# Usage: openarm_isaac/isaac_queue2.sh <sorting checkpoint> [relational checkpoints...]
#        (env: N_REL=50 N_SORT=50 N_CTRL=30 SWITCH_CK=openarm_isaac/runs/gate_m1_ptr_s0/best.pt SMOKE_SORT_CK=<ckpt>)
set -u
cd "$(dirname "$0")/.."
R=openarm_isaac/run_isaac.sh; SCK=$1; shift; SRD=$(dirname "$SCK")
N_REL=${N_REL:-50}; N_SORT=${N_SORT:-50}; N_CTRL=${N_CTRL:-30}; SWITCH_CK=${SWITCH_CK:-openarm_isaac/runs/gate_m1_ptr_s0/best.pt}
filt() { grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" ; }
summ() { grep -a SUMMARY "$1" | cut -c1-700; }

if [ -n "${SMOKE_SORT_CK:-}" ]; then   # one episode of every sorting mode before the long runs (catches errors early)
  $R openarm_isaac/scripts/eval_sort.py "$SMOKE_SORT_CK" 1 7 --out openarm_isaac/out/eval_sort_smoke.json 2>&1 | filt > openarm_isaac/out/eval_sort_smoke.log
  echo "$(date +%H:%M) sorting smoke test: $(summ openarm_isaac/out/eval_sort_smoke.log | cut -c1-300)"
fi
for rck in "$@"; do
  [ -f "$rck" ] || { echo "missing $rck"; continue; }
  rd=$(dirname "$rck")
  $R openarm_isaac/scripts/eval_policy.py "$rck" "$N_REL" 100 --modes informative --out "$rd/eval_main_seed100.json" 2>&1 | filt > "$rd/eval_main_seed100.log"
  echo "$(date +%H:%M) relational $(basename "$rd") informative: $(summ "$rd/eval_main_seed100.log")"
done

switch_rerun() {
  local d; d=$(dirname "$SWITCH_CK")
  $R openarm_isaac/scripts/eval_policy.py "$SWITCH_CK" 50 400 --modes switch --out "$d/eval_switch_seed400.json" 2>&1 | filt > "$d/eval_switch_seed400.log"
  echo "$(date +%H:%M) relation switch rerun: $(summ "$d/eval_switch_seed400.log")"
}
sorting() {
  $R openarm_isaac/scripts/eval_sort.py "$SCK" "$N_SORT" 100 --modes informative,scripted --out "$SRD/eval_sort_main_seed100.json" 2>&1 | filt > "$SRD/eval_sort_main_seed100.log"
  echo "$(date +%H:%M) sorting (informative, scripted): $(summ "$SRD/eval_sort_main_seed100.log")"
  $R openarm_isaac/scripts/eval_sort.py "$SCK" "$N_CTRL" 200 --modes no_demo,final_only,wrong_demo --out "$SRD/eval_sort_controls_seed200.json" 2>&1 | filt > "$SRD/eval_sort_controls_seed200.log"
  echo "$(date +%H:%M) sorting (controls): $(summ "$SRD/eval_sort_controls_seed200.log")"
}

if [ -f "$SRD/eval_test.json" ]; then
  sorting; switch_rerun
else
  switch_rerun
  until [ -f "$SRD/eval_test.json" ]; do sleep 60; done
  sorting
fi
echo ISAAC_QUEUE2_DONE
