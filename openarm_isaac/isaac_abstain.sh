#!/usr/bin/env bash
# The two controls in which the demonstration shows no step (no demonstration, final image only), run with the rule
# that a demonstration without a step lets no patch be picked (scripts/eval_sort.py --abstain-no-step): N_CTRL
# episodes, seed 200. Only the first scene is that of the controls stage of isaac_queue4.sh: that stage also runs
# the demonstration of another rule, for which the generator draws once more per episode.
#   isaac_abstain.sh <sorting checkpoint>   -> <run>/eval_sort_controls_abstain_seed200.{json,log}
# One Isaac process; an existing output file is skipped. (env: N_CTRL=30)
set -u
cd "$(dirname "$0")/.."
CK=$1; D=$(dirname "$CK"); N_CTRL=${N_CTRL:-30}; O=$D/eval_sort_controls_abstain_seed200
[ -f "$CK" ] || { echo "missing $CK"; exit 1; }
[ -f "$O.json" ] && { echo "$(date +%H:%M) $O.json exists, skipped"; exit 0; }
openarm_isaac/run_isaac.sh openarm_isaac/scripts/eval_sort.py "$CK" "$N_CTRL" 200 --modes no_demo,final_only --out "$O.json" --abstain-no-step 2>&1 \
  | grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" > "$O.log"
echo "$(date +%H:%M) $(basename "$D") no step, with the rule: $(grep -a SUMMARY "$O.log" | cut -c1-900)"
echo "ISAAC_ABSTAIN_DONE $(basename "$D")"
