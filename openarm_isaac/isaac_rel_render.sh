#!/usr/bin/env bash
# Relational decisions on repeated renders of one pair, with the frames encoded as rendered and after the JPEG round
# trip of the datasets (scripts/rel_render_probe.py; nothing is executed by the arm):
#   isaac_rel_render.sh <checkpoint,checkpoint,...> [pairs=200] [seed=100] [passes=3] [jpeg=92]
#       -> runs/rel_render_probe_seed<seed>.{json,log}
# One Isaac process. Ends with ISAAC_REL_RENDER_DONE, or with exit code 1 if the probe did not finish.
set -u
cd "$(dirname "$0")/.."
CKS=$1; N=${2:-200}; SEED=${3:-100}; PASSES=${4:-3}; JPEG=${5:-92}
P=openarm_isaac/runs/rel_render_probe_seed$SEED
openarm_isaac/run_isaac.sh openarm_isaac/scripts/rel_render_probe.py "$CKS" "$N" "$SEED" --out "$P.json" --passes "$PASSES" --jpeg "$JPEG" 2>&1 \
  | grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" > "$P.log"
echo "$(date +%H:%M) relational render probe: $(grep -a SUMMARY "$P.log" | cut -c1-200 | tr '\n' ' ')"
if grep -a -q "PROBE_DONE" "$P.log"; then echo "ISAAC_REL_RENDER_DONE"; else
  echo "the relational render probe did not finish: $(grep -a "Error\|Traceback" "$P.log" | tail -2 | cut -c1-200)"; exit 1
fi
