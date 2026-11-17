#!/usr/bin/env bash
# Closed-loop sorting stages with the frames preprocessed as the training frames were: every rendered image goes
# through the JPEG round trip of the datasets (quality 92) before it is encoded (scripts/eval_sort.py --jpeg 92).
# The stages, episodes and seeds are those of isaac_queue4.sh and isaac_nodemo.sh, whose runs encoded the rendered
# image directly; the output files carry the suffix _jpeg.
#   isaac_matched.sh main <sorting checkpoint>      informative demonstration, N_SORT episodes, seed 100
#   isaac_matched.sh switch <sorting checkpoint>    rule switch, N_SWITCH pairs, seed 400
#   isaac_matched.sh controls <sorting checkpoint>  no demonstration, final image only, demonstration of another
#                                                   rule; N_CTRL episodes, seed 200
#   isaac_matched.sh nodemo <sorting checkpoint>    no demonstration alone; N_CTRL episodes, seed 200
# A stage whose output file exists is skipped. One Isaac process at a time. (env: N_SWITCH=50 N_SORT=50 N_CTRL=30)
set -u
cd "$(dirname "$0")/.."
R=openarm_isaac/run_isaac.sh; WHAT=$1; CK=$2; D=$(dirname "$CK"); Q=${JPEG_Q:-92}
N_SWITCH=${N_SWITCH:-50}; N_SORT=${N_SORT:-50}; N_CTRL=${N_CTRL:-30}
filt() { grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" ; }
run() {   # run <episodes> <seed> <modes> <output stem>
  [ -f "$4.json" ] && { echo "$(date +%H:%M) $4.json exists, skipped"; return; }
  # The GPU is shared with other jobs: a stage that ends without its output file and without a single finished
  # episode (CUDA out of memory while the models load) is started again, up to three times, five minutes apart.
  for try in 1 2 3; do
    $R openarm_isaac/scripts/eval_sort.py "$CK" "$1" "$2" --modes "$3" --out "$4.json" --jpeg "$Q" 2>&1 | filt > "$4.log"
    [ -f "$4.json" ] && break
    grep -a -q "^ep " "$4.log" && break
    echo "$(date +%H:%M) $(basename "$D") $3: no output and no episode (try $try): $(grep -a "Error\|Traceback" "$4.log" | tail -1 | cut -c1-200)"
    [ $try = 3 ] || sleep 300
  done
  echo "$(date +%H:%M) $(basename "$D") $3 (JPEG $Q): $(grep -a SUMMARY "$4.log" | cut -c1-900)"
}
[ -f "$CK" ] || { echo "missing $CK"; exit 1; }
case "$WHAT" in
  main)     run "$N_SORT" 100 informative "$D/eval_sort_main_seed100_jpeg" ;;
  switch)   run "$N_SWITCH" 400 switch "$D/eval_sort_switch_seed400_jpeg" ;;
  controls) run "$N_CTRL" 200 no_demo,final_only,wrong_demo "$D/eval_sort_controls_seed200_jpeg" ;;
  nodemo)   run "$N_CTRL" 200 no_demo "$D/eval_sort_nodemo_seed200_jpeg" ;;
  *) echo "unknown stage $WHAT"; exit 1 ;;
esac
echo "ISAAC_MATCHED_DONE $WHAT $(basename "$D")"
