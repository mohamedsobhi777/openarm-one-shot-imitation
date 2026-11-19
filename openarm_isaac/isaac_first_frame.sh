#!/usr/bin/env bash
# First decision of sorting models with the arm exactly at home and after it has moved (scripts/first_frame_probe.py):
#   isaac_first_frame.sh <checkpoint,checkpoint,...> [episodes=30] [seed=100]
#       -> runs/first_frame_probe_seed<seed>.{json,log}
# One Isaac process. Ends with ISAAC_FIRST_FRAME_DONE, or with exit code 1 if the probe did not finish.
set -u
cd "$(dirname "$0")/.."
CKS=$1; N=${2:-30}; SEED=${3:-100}; P=openarm_isaac/runs/first_frame_probe_seed$SEED
openarm_isaac/run_isaac.sh openarm_isaac/scripts/first_frame_probe.py "$CKS" "$N" "$SEED" --out "$P.json" 2>&1 \
  | grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" > "$P.log"
echo "$(date +%H:%M) first-frame probe: $(grep -a SUMMARY "$P.log" | cut -c1-300 | tr '\n' ' ')"
if grep -a -q "PROBE_DONE" "$P.log"; then echo "ISAAC_FIRST_FRAME_DONE"; else
  echo "the first-frame probe did not finish: $(grep -a "Error\|Traceback" "$P.log" | tail -2 | cut -c1-200)"; exit 1
fi
