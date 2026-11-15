#!/usr/bin/env bash
# Offline evaluation of finished sorting checkpoints on one more split on a Colab GPU (no training): cache the frozen
# tokens of the split, then icl.eval_sort_ckpt for every run -> <run>/eval_<name>.json and eval_<name>_rows.json.
# Used for sort_test2, a test split generated after all design choices (gen_sort_dataset.py ... 150 4): the first
# test split was used for the error analysis that led to the last two model changes.
# Upload train/, data/<split> (without tokens) and runs/<run>/{best.pt,config.json} first.
# At the end it writes runs/.queue_done_eval_<name>, the end marker that colab_sync.sh watches.
# Usage on the VM: cd /content/openarm_isaac/train && bash colab_sort_eval_split.sh <split dir> <name> <run> [<run> ...]
set -u
cd /content/openarm_isaac/train
D=/content/openarm_isaac/data; R=/content/openarm_isaac/runs
SPLIT=$1; NAME=$2; shift 2
MARK="$R/.queue_done_eval_$NAME"; rm -f "$MARK"
python -c "import timm" 2>/dev/null || pip -q install timm
[ -f "$D/$SPLIT/tokens/meta.json" ] || python -m icl.cache_sort_tokens "$D/$SPLIT" 2>&1 | grep -v -i warn | tail -1
python -c "
from icl.sort_data import SortStepDataset
SortStepDataset('$D/$SPLIT'); print('labels ready', flush=True)" 2>&1 | grep -v -i warn
for run in "$@"; do
  python -m icl.eval_sort_ckpt "$R/$run/best.pt" "$D/$SPLIT" --name "$NAME" 2>&1 | grep -v -i warning | tail -1 | cut -c1-200
  [ -f "$R/$run/eval_$NAME.json" ] && echo "done $run $(date +%H:%M)" || echo "FAILED $run $(date +%H:%M)"
done
# Optional decision dumps (icl.dump_sort_pointers, CPU, one sample at a time) for error analyses, before the end
# marker: DUMPS="<run>:<split dir>:<name> ..." -> <run>/pointers_<name>.json
for spec in ${DUMPS:-}; do
  IFS=: read -r run split name <<< "$spec"
  [ -f "$D/$split/tokens/meta.json" ] || python -m icl.cache_sort_tokens "$D/$split" 2>&1 | grep -v -i warn | tail -1
  python -m icl.dump_sort_pointers "$R/$run/best.pt" "$D/$split" "$R/$run/pointers_$name.json" all 2>&1 | grep -v -i warning | tail -1 | cut -c1-200
  [ -f "$R/$run/pointers_$name.json" ] && echo "dumped $run $name $(date +%H:%M)" || echo "DUMP FAILED $run $name $(date +%H:%M)"
done
echo "queue exit (queue script) $(date -u +%H:%M:%S)" > "$MARK"
echo SORT_QUEUE_DONE
