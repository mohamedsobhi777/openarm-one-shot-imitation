#!/usr/bin/env bash
# Decision dumps (icl.dump_sort_pointers: CPU, one sample at a time) on a Colab VM, beside a running queue, for the
# error analyses of figs/tables.py (sortpicks, sortmatch). Token caches are built under the same lock as in
# colab_sort_queue3.sh, so a queue that evaluates the split at the same moment does not race on writing them.
# Upload runs/<run>/{best.pt,config.json} and data/<split dir> first.
# Usage on the VM: bash colab_sort_dumps.sh <run>:<split dir>:<name> [...]   -> runs/<run>/pointers_<name>.json
set -u
cd /content/openarm_isaac/train
D=/content/openarm_isaac/data; R=/content/openarm_isaac/runs
for spec in "$@"; do
  IFS=: read -r run split name <<< "$spec"
  flock "$D/$split.lock" bash -c "[ -f '$D/$split/tokens/meta.json' ] || python -m icl.cache_sort_tokens '$D/$split' 2>&1 | grep -v -i warn | tail -1"
  CUDA_VISIBLE_DEVICES= python -m icl.dump_sort_pointers "$R/$run/best.pt" "$D/$split" "$R/$run/pointers_$name.json" all 2>&1 | grep -v -i warning | tail -1 | cut -c1-200
  [ -f "$R/$run/pointers_$name.json" ] && echo "dumped $run $name $(date +%H:%M)" || echo "DUMP FAILED $run $name $(date +%H:%M)"
done
echo DUMPS_DONE
