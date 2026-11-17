#!/usr/bin/env bash
# How much the first decision of sorting models depends on the rendering of the same scene
# (scripts/render_repeat_probe.py: every pair rendered three times in a row, nothing executed):
#   isaac_render_repeat.sh <checkpoint,checkpoint,...> [episodes=20] [seed=100] [image dir]
#       -> runs/render_repeat_probe_seed<seed>.{json,log}
# One Isaac process. Ends with ISAAC_RENDER_REPEAT_DONE, or with exit code 1 if the probe did not finish.
set -u
cd "$(dirname "$0")/.."
CKS=$1; N=${2:-20}; SEED=${3:-100}; IMG=${4:-}; P=openarm_isaac/runs/render_repeat_probe_seed$SEED
openarm_isaac/run_isaac.sh openarm_isaac/scripts/render_repeat_probe.py "$CKS" "$N" "$SEED" --out "$P.json" ${IMG:+--img-dir "$IMG"} 2>&1 \
  | grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" > "$P.log"
echo "$(date +%H:%M) render-repeat probe: $(grep -a SUMMARY "$P.log" | cut -c1-300 | tr '\n' ' ')"
if grep -a -q "PROBE_DONE" "$P.log"; then echo "ISAAC_RENDER_REPEAT_DONE"; else
  echo "the render-repeat probe did not finish: $(grep -a "Error\|Traceback" "$P.log" | tail -2 | cut -c1-200)"; exit 1
fi
