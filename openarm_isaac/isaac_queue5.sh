#!/usr/bin/env bash
# Simulator stage for the meaning-preserving demonstration control of the relational task: every episode is run
# twice on the same task, once with the usual demonstration (key frames rendered by teleporting the target to its
# goal) and once with a demonstration that the scripted expert executes under physics (scripts/eval_policy.py
# --modes informative,physics_demo; neither mode draws from the episode generator, so the pairs share their tasks).
# Usage: openarm_isaac/isaac_queue5.sh [checkpoint]   (env: N_PHYS=50 SEED=500)
set -u
cd "$(dirname "$0")/.."
R=openarm_isaac/run_isaac.sh; CK=${1:-openarm_isaac/runs/gate_m1_ptr_s0/best.pt}; D=$(dirname "$CK")
N_PHYS=${N_PHYS:-50}; SEED=${SEED:-500}; OUT="$D/eval_physdemo_seed$SEED"
filt() { grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" ; }
[ -f "$CK" ] || { echo "missing $CK"; exit 1; }
if [ -f "$OUT.json" ]; then echo "$(date +%H:%M) $OUT.json exists, skipped"
else
  $R openarm_isaac/scripts/eval_policy.py "$CK" "$N_PHYS" "$SEED" --modes informative,physics_demo --out "$OUT.json" 2>&1 | filt > "$OUT.log"
  echo "$(date +%H:%M) $(basename "$D") physics demonstration: $(grep -a SUMMARY "$OUT.log" | cut -c1-900)"
fi
echo "ISAAC_QUEUE5_DONE $(basename "$D")"
