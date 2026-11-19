#!/usr/bin/env bash
# The control without a demonstration alone and without the rule of isaac_abstain.sh: N_CTRL episodes, seed 200.
# For a model that holds still an episode takes seconds, where the controls stage of isaac_queue4.sh (which also
# runs the final image and the demonstration of another rule) takes minutes per episode. The scenes are those of
# isaac_abstain.sh (the generator draws once per episode), and only the first is that of the controls stage.
#   isaac_nodemo.sh <sorting checkpoint>   -> <run>/eval_sort_nodemo_seed200.{json,log}
# One Isaac process; an existing output file is skipped. (env: N_CTRL=30)
set -u
cd "$(dirname "$0")/.."
CK=$1; D=$(dirname "$CK"); N_CTRL=${N_CTRL:-30}; O=$D/eval_sort_nodemo_seed200
[ -f "$CK" ] || { echo "missing $CK"; exit 1; }
[ -f "$O.json" ] && { echo "$(date +%H:%M) $O.json exists, skipped"; exit 0; }
openarm_isaac/run_isaac.sh openarm_isaac/scripts/eval_sort.py "$CK" "$N_CTRL" 200 --modes no_demo --out "$O.json" 2>&1 \
  | grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" > "$O.log"
echo "$(date +%H:%M) $(basename "$D") without a demonstration, no rule: $(grep -a SUMMARY "$O.log" | cut -c1-900)"
echo "ISAAC_NODEMO_DONE $(basename "$D")"
