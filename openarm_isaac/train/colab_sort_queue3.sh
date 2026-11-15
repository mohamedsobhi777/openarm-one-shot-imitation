#!/usr/bin/env bash
# Sorting runs on a Colab GPU, as colab_sort_queue2.sh, with two additions:
# - TRAIN=<dir name under data/> selects the training set (default sort_train; sort_train3k for the doubled set);
# - every finished run is evaluated on val, test and on each further split that is on the VM at that moment
#   (sort_test2, sort_test3, sort_held), so a split uploaded while the runs train is still evaluated. Tokens and
#   labels of a split are built once, under a lock, because parallel jobs would race on writing the caches.
# At the end it writes runs/.queue_done_<jobs file name>, the end marker that colab_sync.sh watches.
# Usage on the VM: cd /content/openarm_isaac/train && [TRAIN=sort_train3k] bash colab_sort_queue3.sh <jobs file>
set -u
cd /content/openarm_isaac/train
D=/content/openarm_isaac/data; R=/content/openarm_isaac/runs; mkdir -p "$R"
TRAIN=${TRAIN:-sort_train}
MARK="$R/.queue_done_$(basename "$1" .txt)"; rm -f "$MARK"
python -c "import timm" 2>/dev/null || pip -q install timm
prep() {   # prep <split dir name>: tokens and step labels, once
  flock "$D/$1.lock" bash -c "
    [ -f '$D/$1/tokens/meta.json' ] || python -m icl.cache_sort_tokens '$D/$1' 2>&1 | grep -v -i warn | tail -1
    [ -f '$D/$1/tokens/labels_sort.npz' ] || python -c \"
from icl.sort_data import SortStepDataset
SortStepDataset('$D/$1')\" 2>&1 | grep -v -i warn"
}
export -f prep
for s in sort_val sort_test "$TRAIN"; do prep "$s"; done
python -c "
from icl.sort_data import SortStepDataset
SortStepDataset('$D/$TRAIN', split='seen', repair=True, demo_scenes=True, rule_aug=0.5)   # first-frame object pixels for --rule-aug
print('labels ready', flush=True)" 2>&1 | grep -v -i warn
job() {
  name=$1; shift
  [ -f "$R/$name/last.pt" ] || python -m icl.train_sort "$D/$TRAIN" "$D/sort_val" --out "$R/$name" "$@" 2>&1 | grep -v -i --line-buffered warning > "$R/$name.log"
  for s in val test test2 test3 held; do
    [ -f "$D/sort_$s/index.jsonl" ] || continue
    prep "sort_$s"
    python -m icl.eval_sort_ckpt "$R/$name/best.pt" "$D/sort_$s" --name $s 2>&1 | grep -v -i warning | tail -1 > /dev/null
  done
  echo "done $name $(date +%H:%M) evaluated on: $(ls "$R/$name" | grep -o 'eval_[a-z0-9]*\.json' | tr '\n' ' ')"
}
export -f job; export D R TRAIN
grep -v '^#' "$1" | grep . | xargs -P 4 -I{} bash -c 'job {}'
echo "queue exit (queue script) $(date -u +%H:%M:%S)" > "$MARK"
echo SORT_QUEUE_DONE
