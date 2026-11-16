#!/usr/bin/env bash
# Simulator stages for the sorting rule switch and for a new sorting model; each call is one stream with one Isaac
# process at a time, and two streams fit side by side on the laptop when nothing else uses it.
#   isaac_queue4.sh switch <sorting checkpoint>   rule switch only (scripts/eval_sort.py --modes switch, N_SWITCH
#                                                 pairs, seed 400): the baseline for the switch test;
#   isaac_queue4.sh full <sorting checkpoint>     informative demonstration (N_SORT episodes, seed 100: the same
#                                                 episodes as the earlier model's run and its scripted ceiling),
#                                                 then the rule switch on the same pairs (seed 400), then the
#                                                 controls (no demo, final image only, demo of another rule;
#                                                 N_CTRL episodes, seed 200).
#   isaac_queue4.sh physdemo <sorting checkpoint> meaning-preserving control: every episode once with the rendered
#                                                 demonstration and once with a demonstration that the scripted
#                                                 expert executes under physics (N_PHYS=30 episodes, seed 500).
#   isaac_queue4.sh main <sorting checkpoint>     the informative stage of "full" only;
#   isaac_queue4.sh controls <sorting checkpoint> the controls stage of "full" only.
# A stage whose output file exists is skipped, so a stopped stream can be restarted.
# (env: N_SWITCH=50 N_SORT=50 N_CTRL=30)
set -u
cd "$(dirname "$0")/.."
R=openarm_isaac/run_isaac.sh; WHAT=$1; CK=$2; D=$(dirname "$CK")
N_SWITCH=${N_SWITCH:-50}; N_SORT=${N_SORT:-50}; N_CTRL=${N_CTRL:-30}
filt() { grep --line-buffered -v -a "Warning\|WARNING\|warn\|^\s*$\|descriptor_database\|GeneratedMessageFactory\|absl::" ; }
summ() { grep -a SUMMARY "$1" | cut -c1-900; }
run() {   # run <episodes> <seed> <modes> <output stem>
  [ -f "$4.json" ] && { echo "$(date +%H:%M) $4.json exists, skipped"; return; }
  # The GPU is shared with other jobs: a stage that ends without its output file and without a single finished
  # episode (CUDA out of memory while the models load) is started again, up to three times, five minutes apart.
  for try in 1 2 3; do
    $R openarm_isaac/scripts/eval_sort.py "$CK" "$1" "$2" --modes "$3" --out "$4.json" 2>&1 | filt > "$4.log"
    [ -f "$4.json" ] && break
    grep -a -q "^ep " "$4.log" && break
    echo "$(date +%H:%M) $(basename "$D") $3: no output and no episode (try $try): $(grep -a -o "torch.OutOfMemoryError[^.]*\.[^.]*\." "$4.log" | head -1 | cut -c1-160)"
    [ $try = 3 ] || sleep 300
  done
  echo "$(date +%H:%M) $(basename "$D") $3: $(summ "$4.log")"
}
[ -f "$CK" ] || { echo "missing $CK"; exit 1; }
if [ "$WHAT" = physdemo ]; then   # demonstration executed under physics against the rendered one, same tasks (N_PHYS episodes, seed 500)
  run "${N_PHYS:-30}" 500 informative,physics_demo "$D/eval_sort_physdemo_seed500"
elif [ "$WHAT" = main ]; then
  run "$N_SORT" 100 informative "$D/eval_sort_main_seed100"
elif [ "$WHAT" = controls ]; then
  run "$N_CTRL" 200 no_demo,final_only,wrong_demo "$D/eval_sort_controls_seed200"
elif [ "$WHAT" = full ]; then
  run "$N_SORT" 100 informative "$D/eval_sort_main_seed100"
  run "$N_SWITCH" 400 switch "$D/eval_sort_switch_seed400"
  run "$N_CTRL" 200 no_demo,final_only,wrong_demo "$D/eval_sort_controls_seed200"
else
  run "$N_SWITCH" 400 switch "$D/eval_sort_switch_seed400"
fi
echo "ISAAC_QUEUE4_DONE $WHAT $(basename "$D")"
