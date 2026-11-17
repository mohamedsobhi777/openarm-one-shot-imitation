#!/usr/bin/env bash
# As isaac_render_noise.sh, with a tag in the name of the output, so that a second set of checkpoints does not
# overwrite the first:
#   isaac_render_noise_tag.sh <tag> <checkpoint,checkpoint,...> [episodes=100] [seed=100] [passes=6] [mean=3] [sub=0] [jpeg=92]
#       -> runs/render_noise_probe_seed<seed>_p<passes>_jpeg_<tag>.{json,log}
# One Isaac process. Ends with ISAAC_RENDER_NOISE_DONE, or with exit code 1 if the probe did not finish.
set -u
cd "$(dirname "$0")/.."
TAG=$1; CKS=$2; N=${3:-100}; SEED=${4:-100}; PASSES=${5:-6}; MEAN=${6:-3}; SUB=${7:-0}; JPEG=${8:-92}
P=openarm_isaac/runs/render_noise_probe_seed${SEED}_p${PASSES}_jpeg_$TAG
[ -f "$P.json" ] && grep -a -q "PROBE_DONE" "$P.log" 2>/dev/null && { echo "$P.json exists, skipped"; echo "ISAAC_RENDER_NOISE_DONE"; exit 0; }
openarm_isaac/run_isaac.sh openarm_isaac/scripts/render_noise_probe.py "$CKS" "$N" "$SEED" --out "$P.json" --passes "$PASSES" --mean "$MEAN" --sub "$SUB" --jpeg "$JPEG" 2>&1 \
  | grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" > "$P.log"
echo "$(date +%H:%M) render-noise probe $TAG: $(grep -a SUMMARY "$P.log" | cut -c1-300 | tr '\n' ' ')"
if grep -a -q "PROBE_DONE" "$P.log"; then echo "ISAAC_RENDER_NOISE_DONE"; else
  echo "the render-noise probe did not finish: $(grep -a "Error\|Traceback" "$P.log" | tail -2 | cut -c1-200)"; exit 1
fi
