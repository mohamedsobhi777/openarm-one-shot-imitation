#!/usr/bin/env bash
# Sorting runs on a Colab GPU: cache frozen tokens from the uploaded images, compute the step labels once (parallel
# jobs would race on writing the label cache), then run the jobs of a jobs file in parallel ("name flags..." per line),
# each followed by the offline evaluation on val and test (icl.eval_sort_ckpt -> <run>/eval_{val,test}.json), and on
# the second test split (eval_test2.json) when data/sort_test2 was uploaded.
# At the end it writes runs/.queue_done_<jobs file name>, the end marker that colab_sync.sh can watch when the kernel
# connection that launched the queue has been lost.
# Usage on the VM: cd /content/openarm_isaac/train && bash colab_sort_queue2.sh <jobs file>
set -u
cd /content/openarm_isaac/train
D=/content/openarm_isaac/data; R=/content/openarm_isaac/runs; mkdir -p "$R"
MARK="$R/.queue_done_$(basename "$1" .txt)"; rm -f "$MARK"   # end marker for colab_sync.sh (rsynced with the runs)
python -c "import timm" 2>/dev/null || pip -q install timm
EXTRA=""; [ -f "$D/sort_test2/index.jsonl" ] && EXTRA=test2   # second test split, evaluated as well when it was uploaded
for s in sort_val sort_test ${EXTRA:+sort_$EXTRA} sort_train; do [ -f "$D/$s/tokens/meta.json" ] || python -m icl.cache_sort_tokens "$D/$s" 2>&1 | grep -v -i warn | tail -1; done
python -c "
from icl.sort_data import SortStepDataset
for s in ['sort_train', 'sort_val', 'sort_test'] + (['sort_$EXTRA'] if '$EXTRA' else []):
    SortStepDataset('$D/' + s)
SortStepDataset('$D/sort_train', split='seen', repair=True, demo_scenes=True, rule_aug=0.5)   # first-frame object pixels for --rule-aug
print('labels ready', flush=True)" 2>&1 | grep -v -i warn
job() {
  name=$1; shift
  [ -f "$R/$name/last.pt" ] || python -m icl.train_sort "$D/sort_train" "$D/sort_val" --out "$R/$name" "$@" 2>&1 | grep -v -i --line-buffered warning > "$R/$name.log"
  for s in val test $EXTRA; do python -m icl.eval_sort_ckpt "$R/$name/best.pt" "$D/sort_$s" --name $s 2>&1 | grep -v -i warning | tail -1 > /dev/null; done
  echo "done $name $(date +%H:%M)"
}
export -f job; export D R EXTRA
grep -v '^#' "$1" | grep . | xargs -P 4 -I{} bash -c 'job {}'
echo "queue exit (queue script) $(date -u +%H:%M:%S)" > "$MARK"
echo SORT_QUEUE_DONE
