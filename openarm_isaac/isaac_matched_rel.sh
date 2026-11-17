#!/usr/bin/env bash
# Relational closed loop with the frames preprocessed as the training frames were: every rendered image goes through
# the JPEG round trip of the datasets (quality 92) before it is encoded (scripts/eval_policy.py --jpeg 92). Episodes,
# seeds and modes are those of the earlier runs, which encoded the rendered image directly; the output files carry
# the suffix _jpeg.
#   isaac_matched_rel.sh main <relational checkpoint>     informative demonstration, N_REL episodes, seed 100
#                                                         (as isaac_queue2.sh ran the second and third seed)
#   isaac_matched_rel.sh mainobj <relational checkpoint>  informative and object switch, N_REL episodes, seed 100
#                                                         (as isaac_queue.sh ran the first seed; give N_REL=100)
# A stage whose output file exists is skipped. One Isaac process at a time. (env: N_REL=50 JPEG_Q=92)
set -u
cd "$(dirname "$0")/.."
R=openarm_isaac/run_isaac.sh; WHAT=$1; CK=$2; D=$(dirname "$CK"); Q=${JPEG_Q:-92}; N_REL=${N_REL:-50}
filt() { grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" ; }
run() {   # run <episodes> <seed> <modes> <output stem>
  [ -f "$4.json" ] && { echo "$(date +%H:%M) $4.json exists, skipped"; return; }
  $R openarm_isaac/scripts/eval_policy.py "$CK" "$1" "$2" --modes "$3" --out "$4.json" --jpeg "$Q" 2>&1 | filt > "$4.log"
  echo "$(date +%H:%M) $(basename "$D") $3 (JPEG $Q): $(grep -a SUMMARY "$4.log" | cut -c1-700)"
}
[ -f "$CK" ] || { echo "missing $CK"; exit 1; }
case "$WHAT" in
  main)    run "$N_REL" 100 informative "$D/eval_main_seed100_jpeg" ;;
  mainobj) run "$N_REL" 100 informative,switch_obj "$D/eval_mainobj_seed100_jpeg" ;;
  *) echo "unknown stage $WHAT"; exit 1 ;;
esac
echo "ISAAC_MATCHED_REL_DONE $WHAT $(basename "$D")"
