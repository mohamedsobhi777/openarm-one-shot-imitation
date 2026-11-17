#!/usr/bin/env bash
# Test-retest of the sorting decisions when the same pair is rendered again (scripts/render_noise_probe.py: every
# pair rendered several times with all its execution frames, nothing executed by the arm):
#   isaac_render_noise.sh <checkpoint,checkpoint,...> [episodes=50] [seed=100] [passes=3] [mean=0] [sub=10] [jpeg=0]
#       -> runs/render_noise_probe_seed<seed>[_p<passes>][_jpeg].{json,log}   (_p<passes> if not 3 passes)
# mean: also decide on the mean of the frozen tokens over that many passes; sub: number of pairs on which the
# renderer's subframes are probed; jpeg: also decide on every frame after a JPEG round trip of that quality (the
# datasets use 92). One Isaac process. Ends with ISAAC_RENDER_NOISE_DONE, or with exit code 1 if the probe did not
# finish.
set -u
cd "$(dirname "$0")/.."
CKS=$1; N=${2:-50}; SEED=${3:-100}; PASSES=${4:-3}; MEAN=${5:-0}; SUB=${6:-10}; JPEG=${7:-0}
P=openarm_isaac/runs/render_noise_probe_seed$SEED; [ "$PASSES" != 3 ] && P=${P}_p$PASSES; [ "$JPEG" != 0 ] && P=${P}_jpeg
openarm_isaac/run_isaac.sh openarm_isaac/scripts/render_noise_probe.py "$CKS" "$N" "$SEED" --out "$P.json" --passes "$PASSES" --mean "$MEAN" --sub "$SUB" --jpeg "$JPEG" 2>&1 \
  | grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" > "$P.log"
echo "$(date +%H:%M) render-noise probe: $(grep -a SUMMARY "$P.log" | cut -c1-300 | tr '\n' ' ')"
if grep -a -q "PROBE_DONE" "$P.log"; then echo "ISAAC_RENDER_NOISE_DONE"; else
  echo "the render-noise probe did not finish: $(grep -a "Error\|Traceback" "$P.log" | tail -2 | cut -c1-200)"; exit 1
fi
